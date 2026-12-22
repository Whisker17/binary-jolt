import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CoveredCycles

/-!
# One coverage draw sequence followed by grouped slots on the rebound report

The typed transcript determines both the selections and the unread cycle wire.
Only an accepted value identity exposes that family's coefficients. Slot and
cycle checks remain in order regardless of their truth values.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction PFunctor Verifier Verifier.Transcript Router.Cycles
open Integer Integer.Bridge Protocol Hosted
open Integer.Records (SparseOutput)
open Straddle (Family ValueFields)
open Commitment (Closing closingSpec closingReply bothReplies branchTranscript)
open FinalGather (History)
open private GroupedSlots.child_cases from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.Exchange

namespace IntegerHost

open private planned registered_plan integerMoves from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.IntegerSchedule
open private joinedCore from BinaryJoltQed.Piop.Composition.Proofs.Reduction.EnclosingInteger
open private postMoves from BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule
open private CoverageJoin.bind_eval CoverageJoin.host_configuration from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.CoverageJoin

namespace ReboundCoverage

variable {B : OracleBundle}

section Exchange

open Router.Slots
open GroupedSlots (Gs slots pull resume)

variable {a : Admitted} {v : Reduce.Cycles.TableView a B} {q : OracleProtocolSpec}
    (p : Placement v) (n : Memory.Bytecode.NativeConfiguration a) (c : Closing p)

/-- The index of the slot transcript records the very samples just read. -/
abbrev Cut (q : OracleProtocolSpec) :=
  Σ xs : Selections p.frame,
    OracleTranscript (Virtual.configuredProtocolSpec (ActualGather.exitOf p) (Gs p n c xs)) ×
      OracleTranscript q

private def configured (gs : List (Virtual.RoutedGather B)) (nz : gs ≠ [])
    (tr : OracleTranscript (Virtual.batchProtocolSpec (ActualGather.exitOf p))) :
    OracleTranscript (Virtual.configuredProtocolSpec (ActualGather.exitOf p) gs) := by
  cases gs with
  | nil => exact (nz rfl).elim
  | cons => exact tr

private theorem configured_eval (gs : List (Virtual.RoutedGather B)) (nz : gs ≠ [])
    (eq : ActualGather.Result p = SlotResult a p.frame gs) (d : B.Data)
    (tr : OracleTranscript (Virtual.batchProtocolSpec (ActualGather.exitOf p))) :
    let r := (Virtual.batchProtocol ⟨a.logT⟩ c.routing gs (ActualGather.exitOf p) c.input).eval d tr
    (Virtual.configuredProtocol ⟨a.logT⟩ c.routing (ActualGather.exitOf p) gs c.input).eval
      d (configured p gs nz tr) = (r.1, cast eq r.2.1, r.2.2) := by
  cases gs with
  | nil => exact (nz rfl).elim
  | cons =>
    intro r
    have pack {X Y Z : Type} (v : X × Y × Z) (e : Y = Y) :
        v = (v.1, cast e v.2.1, v.2.2) := rfl
    exact pack r eq

variable {f : Family} (h : History p.frame f)
    (occ : p.frame.ranks .load ≠ 0 ∨ p.frame.ranks .store ≠ 0)

/-- The five-coordinate draw supplies the last triple and the first two
coordinates of the slot batch. Split the rest immediately after slots.
`crates/binary-jolt-verifier/src/grinding/phase.rs::PhaseGroups::straddle_gather` -/
def lastChild (x : Point p.frame f) (m : Message f) :
    (answer : Option (ValueFields F128)) → decode f m = answer →
      OracleTranscript (Commitment.closingChild (ActualGather.exitOf p) q answer) →
        Option (Cut p n c q)
  | none, _ => fun _ => none
  | some sent, good => fun ⟨z, tail⟩ =>
    let u := Commitment.decodedReply p n c h x m sent good
    let xs := u.selections (ActualGather.triple z)
    let parts := Generic.Transcript.split (ActualGather.Unread (ActualGather.exitOf p))
      (fun _ => q) tail
    some ⟨xs, configured p (Gs p n c xs) (GroupedSlots.nonempty p n c occ xs)
      ⟨ActualGather.lanes z, parts.1⟩, parts.2⟩

def readLast : OracleTranscript (closingSpec p.frame f q) → Option (Cut p n c q)
  | ⟨x, m, t⟩ => lastChild (q := q) p n c h occ x m (decode f m) rfl t

private theorem last_branch (x : Point p.frame f) (m : Message f)
    (answer : Option (ValueFields F128)) (eq : decode f m = answer)
    (t : OracleTranscript (Commitment.closingChild (ActualGather.exitOf p) q answer)) :
    readLast p n c h occ (q := q)
      ⟨x, m, branchTranscript (Commitment.closingChild (ActualGather.exitOf p) q) eq t⟩ =
      lastChild (q := q) p n c h occ x m answer eq t := by
  subst answer
  rfl

variable (l : p.frame.ranks .load ≠ 0) (s : p.frame.ranks .store ≠ 0)

def loadChild (x : Point p.frame .load) (m : Message .load) :
    (answer : Option (ValueFields F128)) → decode .load m = answer →
      OracleTranscript (afterSpec (closingSpec p.frame .store q) answer) → Option (Cut p n c q)
  | none, _ => fun _ => none
  | some sent, good => fun ⟨coeff, t⟩ =>
    readLast (q := q) p n c (.both l s ⟨x, m, sent, good, coeff⟩) (.inl l) t

def readBoth : OracleTranscript (oneSpec p.frame .load (closingSpec p.frame .store q)) →
    Option (Cut p n c q)
  | ⟨x, m, t⟩ => loadChild (q := q) p n c l s x m (decode .load m) rfl t

private theorem load_branch (x : Point p.frame .load) (m : Message .load)
    (answer : Option (ValueFields F128)) (eq : decode .load m = answer)
    (t : OracleTranscript (afterSpec (closingSpec p.frame .store q) answer)) :
    readBoth p n c l s (q := q)
      ⟨x, m, branchTranscript (afterSpec (closingSpec p.frame .store q)) eq t⟩ =
      loadChild (q := q) p n c l s x m answer eq t := by
  subst answer
  rfl

variable (active : ∀ u ∈ c.first.provider, u.gathers ≠ [])

/-- A projection of the supplied wire. With M alone the entire prefix is
the configured slot transcript. A rejected reply has no unread child. -/
def readCut (tr : OracleTranscript (GroupedSlots.wire p.frame q)) : Option (Cut p n c q) :=
  if hl : p.frame.ranks .load = 0 then
    if hs : p.frame.ranks .store = 0 then
      let xs := GroupedSlots.absentSelections p.frame hl hs
      let t := pull (GroupedSlots.wire_configured (q := q) p n c active hl hs) tr
      let parts := Generic.Transcript.split
        (Virtual.configuredProtocolSpec (ActualGather.exitOf p) (Gs p n c xs)) (fun _ => q) t
      some ⟨xs, parts.1, parts.2⟩
    else readLast (q := q) p n c (.storeOnly hl hs) (.inr hs)
      (pull (GroupedSlots.wire_store p.frame q hl hs) tr)
  else if hs : p.frame.ranks .store = 0 then
    readLast (q := q) p n c (.loadOnly hl hs) (.inl hl)
      (pull (GroupedSlots.wire_load p.frame q hl hs) tr)
  else readBoth (q := q) p n c hl hs (pull (GroupedSlots.wire_both p.frame q hl hs) tr)

variable (k : ∀ xs : Selections p.frame, SlotResult a p.frame (Gs p n c xs) →
    Script B .empty Unit q)

abbrev Outcome := List Choreo.VerifierCheck × Unit × OracleBundle.empty.Data

def rejected (d : B.Data) : Outcome :=
  (Choreo.check "misaligned value identity" false (Batches.discard B ())).eval d ⟨⟩

private def continueAt (d : B.Data) : Option (Cut p n c q) → Outcome
  | none => rejected d
  | some ⟨xs, t, rest⟩ =>
    let slot := (slots p n c xs).eval d t
    let later := (k xs slot.2.1).eval slot.2.2 rest
    (slot.1 ++ later.1, later.2)

private theorem continue_path (d : B.Data) (path : Cut p n c q) :
    let slot := (slots p n c path.1).eval d path.2.1
    let later := (k path.1 slot.2.1).eval slot.2.2 path.2.2
    continueAt p n c k d (some path) = (slot.1 ++ later.1, later.2) := by
  obtain ⟨xs, t, rest⟩ := path
  rfl

private theorem continue_some (xs : Selections p.frame) (d : B.Data)
    (t : OracleTranscript (Virtual.configuredProtocolSpec (ActualGather.exitOf p) (Gs p n c xs)))
    (rest : OracleTranscript q) :
    let slot := (slots p n c xs).eval d t
    let later := (k xs slot.2.1).eval d rest
    continueAt p n c k d (some ⟨xs, t, rest⟩) = (slot.1 ++ later.1, later.2) := by
  intro slot later
  have same : slot.2.2 = d := (GroupedSlots.slots_eval p n c xs d t).1
  change (slot.1 ++ ((k xs slot.2.1).eval slot.2.2 rest).1,
    ((k xs slot.2.1).eval slot.2.2 rest).2) = _
  rewrite [same]
  rfl

private theorem batch_eval (xs : Selections p.frame) (d : B.Data)
    (t : OracleTranscript (Virtual.batchProtocolSpec (ActualGather.exitOf p)))
    (rest : OracleTranscript q) (r : List Choreo.VerifierCheck × ActualGather.Result p × B.Data)
    (eq : r = (Virtual.batchProtocol ⟨a.logT⟩ c.routing (Gs p n c xs)
      (ActualGather.exitOf p) c.input).eval d t) :
    let later := (resume p n c occ k xs r.2.1).eval d rest
    (r.1 ++ later.1, later.2) = continueAt p n c k d
      (some ⟨xs, configured p (Gs p n c xs) (GroupedSlots.nonempty p n c occ xs) t, rest⟩) := by
  intro later
  have same := configured_eval p c (Gs p n c xs) (GroupedSlots.nonempty p n c occ xs)
    (GroupedSlots.result_eq p n c occ xs) d t
  dsimp only at same
  rewrite [← eq] at same
  rewrite [continue_some]
  dsimp only [slots]
  rewrite [same]
  rfl

set_option maxHeartbeats 600000 in
private theorem last_eval (d : B.Data) (tr : OracleTranscript (closingSpec p.frame f q)) :
    (closingReply p n c h (Batches.discard B ()) (resume p n c occ k)).eval d tr =
      continueAt p n c k d (readLast p n c h occ tr) := by
  obtain ⟨x, m, t⟩ := tr
  rcases GroupedSlots.child_cases (Commitment.closingChild (ActualGather.exitOf p) q)
      (decode f m) t with ⟨bad, u, rfl⟩ | ⟨sent, good, u, rfl⟩
  · cases u
    rewrite (config := { transparency := .default }) [last_branch (q := q) p n c h occ x m]
    exact (Commitment.closingReply_reject p n c h (Batches.discard B ())
      (resume p n c occ k) x m bad d).1
  · obtain ⟨z, tail⟩ := u
    obtain ⟨t, rest, rfl⟩ : ∃ t rest, Generic.Transcript.append
        (ActualGather.Unread (ActualGather.exitOf p)) (fun _ => q) t rest = tail :=
      ⟨_, _, Generic.Transcript.append_split _ _ tail⟩
    rewrite (config := { transparency := .default }) [last_branch (q := q) p n c h occ x m]
    simp only [lastChild, Generic.Transcript.split_append]
    have second := batch_eval p n c occ k
      ((Commitment.decodedReply p n c h x m sent good).selections (ActualGather.triple z))
      d ⟨ActualGather.lanes z, t⟩ rest
      (((Commitment.decodedReply p n c h x m sent good).slots
        ((Commitment.decodedReply p n c h x m sent good).sample (ActualGather.triple z))).eval
          d ⟨ActualGather.lanes z, t⟩) rfl
    have first := GroupedSlots.closing_eval p n c (Batches.discard B ()) h
      (resume p n c occ k) x m sent good d z t rest
    have result := first.1.trans second
    exact result

private theorem both_eval (d : B.Data)
    (tr : OracleTranscript (oneSpec p.frame .load (closingSpec p.frame .store q))) :
    (bothReplies p n c (Batches.discard B ()) (resume p n c (.inl l) k) l s).eval d tr =
      continueAt p n c k d (readBoth p n c l s tr) := by
  obtain ⟨x, m, t⟩ := tr
  rcases GroupedSlots.child_cases (afterSpec (closingSpec p.frame .store q))
      (decode .load m) t with ⟨bad, u, rfl⟩ | ⟨sent, good, u, rfl⟩
  · cases u
    rewrite (config := { transparency := .default }) [load_branch (q := q) p n c l s x m]
    exact GroupedSlots.first_reject p n c (Batches.discard B ()) (resume p n c (.inl l) k)
      l s x m bad d
  · obtain ⟨coeff, rest⟩ := u
    rewrite (config := { transparency := .default }) [load_branch (q := q) p n c l s x m]
    exact (GroupedSlots.first_accept p n c (Batches.discard B ())
      (resume p n c (.inl l) k) l s x m sent good coeff d rest).trans
      (last_eval p n c (.both l s ⟨x, m, sent, good, coeff⟩) (.inl l) k d rest)

private theorem exchange_eval (d : B.Data) (tr : OracleTranscript (GroupedSlots.wire p.frame q)) :
    (GroupedSlots.run p n c active (Batches.discard B ()) k).eval d tr =
      continueAt p n c k d (readCut p n c active tr) := by
  by_cases hl : p.frame.ranks .load = 0
  · by_cases hs : p.frame.ranks .store = 0
    · rewrite [readCut, dite_eq_left hl, dite_eq_left hs,
        GroupedSlots.neither_eval p n c active (Batches.discard B ()) k hl hs d tr]
      let xs := GroupedSlots.absentSelections p.frame hl hs
      let t := pull (GroupedSlots.wire_configured (q := q) p n c active hl hs) tr
      let parts := Generic.Transcript.split
        (Virtual.configuredProtocolSpec (ActualGather.exitOf p) (Gs p n c xs)) (fun _ => q) t
      exact (continue_some p n c k xs d parts.1 parts.2).symm
    · rewrite [readCut, dite_eq_left hl, dite_eq_right hs,
        GroupedSlots.run_eval_store p n c active (Batches.discard B ()) k hl hs d tr]
      exact last_eval p n c (.storeOnly hl hs) (.inr hs) k d
        (pull (GroupedSlots.wire_store p.frame q hl hs) tr)
  · by_cases hs : p.frame.ranks .store = 0
    · rewrite [readCut, dite_eq_right hl, dite_eq_left hs,
        GroupedSlots.run_eval_load p n c active (Batches.discard B ()) k hl hs d tr]
      exact last_eval p n c (.loadOnly hl hs) (.inl hl) k d
        (pull (GroupedSlots.wire_load p.frame q hl hs) tr)
    · rewrite [readCut, dite_eq_right hl, dite_eq_right hs,
        GroupedSlots.run_eval_both p n c active (Batches.discard B ()) k hl hs d tr]
      exact both_eval p n c hl hs k d (pull (GroupedSlots.wire_both p.frame q hl hs) tr)

end Exchange

/-- The public wire is independent of the report, pointer, coverage and
crossing samples. The grouped reader owns the only slot window. -/
def plannedMoves (a : Admitted) (frame : Spec.Epoch1.PlacedHeader)
    (reservation : Spec.IntegerPlacement) (layout : Integer.Records.MLayout) (levels : ℕ) : Moves :=
  let w := planned frame reservation layout
  let fs := families frame
  let cycles := (joinedCore a.logT fs 5 (w.sources + w.reads + fs.crossingCount)).followedBy
    ((postMoves fs).followedBy .done)
  let tail := cycles.followedBy (integerMoves a frame reservation layout levels)
  letI : Choreo.HasUniformChallenges tail.spec := ⟨tail.uniform⟩
  (Moves.batch (coverageProtocolSpec w.logRecords w.endpoints)).followedBy
    (Moves.batch (GroupedSlots.wire frame tail.spec))

section Layout

variable {b : BridgeView B} {p : Placement (committedTable b)}
    (front : IntegerLayout p) (fit : BridgeShape p) (pointer : ℕ → ℕ)
    (route : Family → ℕ → ℕ) (cert : PointerCertificateView b) (access : FrontAccess front)
    (seed : B.Data)

abbrev actualSpec (front : IntegerLayout p) :=
  FreeM.append (coverageProtocolSpec b.logRecords b.registration.endpointCount)
    fun _ => (CoveredCycles.moves front).spec

include seed in
theorem schedule :
    actualSpec front = (plannedMoves b.admitted p.frame front.reservation
      front.front.stage.plan.layout front.front.stage.levels.nonterminalCount).spec := by
  have first := congrArg (fun w : RecordWindows => coverageProtocolSpec w.logRecords w.endpoints)
    (registered_plan front seed)
  exact congrArg₂ (fun s t : OracleProtocolSpec => FreeM.append s fun _ => t)
    first (CoveredCycles.planned_wire front seed)

/-- Bind registration once. The coverage value fixes the M provider of the
grouped reader, which resumes at cycles on its configured slot result.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` -/
def bindCoverage : Script B .empty Unit (actualSpec front) :=
  (coverageProtocol b b.registration.endpointValues).bind fun cov =>
    CoveredCycles.afterCoverage front fit pointer route cov cert access seed

theorem bindCoverage_eval (d : B.Data) (tr : OracleTranscript (actualSpec front)) :
    let parts := Generic.Transcript.split (coverageProtocolSpec b.logRecords
      b.registration.endpointCount) (fun _ => (CoveredCycles.moves front).spec) tr
    let q := (coverageProtocol b b.registration.endpointValues).eval d parts.1
    let child := (CoveredCycles.afterCoverage front fit pointer route q.2.1 cert access seed).eval
      q.2.2 parts.2
    (bindCoverage front fit pointer route cert access seed).eval d tr = (q.1 ++ child.1, child.2) :=
  CoverageJoin.bind_eval (coverageProtocol b b.registration.endpointValues)
    (fun cov => CoveredCycles.afterCoverage front fit pointer route cov cert access seed) d tr

variable (cov : Coverage b)

/-- The full cut on a decoded branch, including the pending split check,
the ordered checks of the integer suffix and its final oracle return.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def ThroughSlots (d : B.Data) (out : Outcome)
    (path : Cut p b.bytecode (CoveredCycles.closing front pointer route cov)
      (CoveredCycles.localTail front).spec) : Prop :=
  let xs := path.1
  let c := CoveredCycles.closing front pointer route cov
  let slot := (GroupedSlots.slots p b.bytecode c xs).eval d path.2.1
  let m := CoveredCycles.joined front fit pointer route cov xs
  let i := CoveredCycles.integer front fit pointer route cov xs
  let tail := (CoveredCycles.remaining front).spec
  let split := Generic.Transcript.split i.checked.checkedSpec (fun _ => tail)
    (cast (congrArg (fun w => OracleTranscript w)
      (CoveredCycles.schedule front fit pointer route cov xs)) path.2.2)
  let cycle := (i.checked.run slot.2.1).eval slot.2.2 split.1
  let last := ((withInteger m i cert front access cycle.2.1).run tail
    (CoveredCycles.remaining_follows front fit pointer route cov cert access seed xs cycle.2.1)).eval
      cycle.2.2 split.2
  slot.2.2 = d ∧ Native.Counted (domain := ⟨b.admitted.logT⟩)
    (exit := (families p.frame).exitShape) (CoveredCycles.gathers front pointer route cov xs)
      slot.2.1 ∧
    (cycle.1 ++ last.1).head? = some ⟨"ProofShape: pending split",
      m.toJoinHost.registered.splits (domain := ⟨b.admitted.logT⟩) (exit := m.toJoinHost.exit)
        slot.2.1⟩ ∧
    out = (slot.1 ++ (cycle.1 ++ last.1), last.2)

private theorem prefix_eq (before : List Choreo.VerifierCheck) {x y : Outcome} (eq : x = y) :
    (before ++ x.1, x.2) = (before ++ y.1, y.2) :=
  congrArg (fun z : Outcome => (before ++ z.1, z.2)) eq

set_option maxHeartbeats 1000000 in
private theorem through_eval (d : B.Data)
    (path : Cut p b.bytecode (CoveredCycles.closing front pointer route cov)
      (CoveredCycles.localTail front).spec) :
    ThroughSlots front fit pointer route cert access seed cov d
      (continueAt p b.bytecode (CoveredCycles.closing front pointer route cov)
        (CoveredCycles.run front fit pointer route cov cert access seed) d (some path)) path := by
  unfold ThroughSlots
  intro xs c slot m i tail split cycle last
  let later := (CoveredCycles.run front fit pointer route cov cert access seed xs slot.2.1).eval
    slot.2.2 path.2.2
  have facts := GroupedSlots.slots_eval p b.bytecode c xs d path.2.1
  have step : later = (cycle.1 ++ last.1, last.2) :=
    CoveredCycles.run_eval front fit pointer route cov cert access seed
      xs slot.2.1 slot.2.2 path.2.2
  have first := CoveredCycles.pending_split front fit pointer route cov cert access seed
    xs slot.2.1 slot.2.2 path.2.2
  refine ⟨facts.1, facts.2, ?_, ?_⟩
  · exact (congrArg (fun z : Outcome => z.1.head?) step).symm.trans first
  · have start := continue_path p b.bytecode c
      (CoveredCycles.run front fit pointer route cov cert access seed) d path
    have finish := prefix_eq slot.1 step
    dsimp only [later, slot, xs] at finish
    exact start.trans finish

/-- The selection and both parts of the slot cut come from the supplied
transcript. The stop branch has only the failing identity check. -/
def ExchangeResult (d : B.Data) (tr : OracleTranscript (CoveredCycles.moves front).spec)
    (out : Outcome) : Prop :=
  let c := CoveredCycles.closing front pointer route cov
  let path := readCut (q := (CoveredCycles.localTail front).spec) p b.bytecode c
    (AdmittedShape.coverage_active front pointer cov) tr
  path.elim (out = rejected d ∧ out.1.all Choreo.VerifierCheck.holds = false)
    (ThroughSlots front fit pointer route cert access seed cov d out)

private theorem cut_eval (d : B.Data)
    (path : Option (Cut p b.bytecode (CoveredCycles.closing front pointer route cov)
      (CoveredCycles.localTail front).spec)) :
    let out := continueAt p b.bytecode (CoveredCycles.closing front pointer route cov)
      (CoveredCycles.run front fit pointer route cov cert access seed) d path
    path.elim (out = rejected d ∧ out.1.all Choreo.VerifierCheck.holds = false)
      (ThroughSlots front fit pointer route cert access seed cov d out) := by
  cases path with
  | none => exact ⟨rfl, rfl⟩
  | some path => exact through_eval front fit pointer route cert access seed cov d path

set_option maxHeartbeats 800000 in
theorem child_eval (d : B.Data) (tr : OracleTranscript (CoveredCycles.moves front).spec) :
    ExchangeResult front fit pointer route cert access seed cov d tr
      ((CoveredCycles.afterCoverage front fit pointer route cov cert access seed).eval d tr) := by
  let c := CoveredCycles.closing front pointer route cov
  let k := CoveredCycles.run front fit pointer route cov cert access seed
  let active := AdmittedShape.coverage_active front pointer cov
  have step := exchange_eval (q := (CoveredCycles.localTail front).spec)
    p b.bytecode c active k d tr
  refine (congrArg (ExchangeResult front fit pointer route cert access seed cov d tr) step).mpr ?_
  exact cut_eval front fit pointer route cert access seed cov d
    (readCut (q := (CoveredCycles.localTail front).spec) p b.bytecode c active tr)

/-- A zero-dimensional point still has the unique typed value. The two
membership coefficients follow all the endpoints on this same transcript.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
theorem draws (b : BridgeView B) (d : B.Data)
    (tr : OracleTranscript (coverageProtocolSpec b.logRecords b.registration.endpointCount)) :
    (coverageProtocol b b.registration.endpointValues).eval d tr =
      ([], (⟨tr.1, tr.2.1, gatherValue b.registration b.live tr.1 tr.2.1
        b.registration.endpointValues⟩ : Coverage b), d) := by
  obtain ⟨point, coeff, ⟨⟩⟩ := tr
  rfl

/-- Coverage, the M-first source order and the complete grouped suffix on
one wire. The seed only supplies the sparse-window proof. -/
def Evaluated (d : B.Data) (tr : OracleTranscript (actualSpec front)) (out : Outcome) : Prop :=
  let parts := Generic.Transcript.split (coverageProtocolSpec b.logRecords
    b.registration.endpointCount) (fun _ => (CoveredCycles.moves front).spec) tr
  let q := (coverageProtocol b b.registration.endpointValues).eval d parts.1
  let src := Placed.fixed p b.bytecode route
  let weights := gatherWeight b.registration b.live q.2.1.membershipPoint q.2.1.coefficients
  q = ([], (⟨parts.1.1, parts.1.2.1, gatherValue b.registration b.live parts.1.1 parts.1.2.1
      b.registration.endpointValues⟩ : Coverage b), d) ∧
    (∀ xs : Selections p.frame,
      let gs := CoveredCycles.gathers front pointer route q.2.1 xs
      gs ≠ [] ∧ gs = mGathers b weights q.2.1.gatherValues pointer ++
        ((xs.load.entry src).toList ++ (xs.store.entry src).toList).flatMap
          (fun entry => [entry.gather, entry.ram])) ∧
    ExchangeResult front fit pointer route cert access seed q.2.1 q.2.2 parts.2 out

private theorem empty_prefix (checks : List Choreo.VerifierCheck) (x y : Outcome)
    (eq : x = (checks ++ y.1, y.2)) (empty : checks = []) : x = y := by
  rewrite [empty, List.nil_append] at eq
  exact eq

set_option maxHeartbeats 800000 in
theorem evaluated (d : B.Data) (tr : OracleTranscript (actualSpec front)) :
    Evaluated front fit pointer route cert access seed d tr
      ((bindCoverage front fit pointer route cert access seed).eval d tr) := by
  unfold Evaluated
  intro parts q src weights
  refine ⟨draws b d parts.1, fun xs => CoveredCycles.registration front pointer route q.2.1 xs, ?_⟩
  have kept : q.1 = [] := congrArg Prod.fst (draws b d parts.1)
  have step := empty_prefix q.1 ((bindCoverage front fit pointer route cert access seed).eval d tr)
    ((CoveredCycles.afterCoverage front fit pointer route q.2.1 cert access seed).eval q.2.2 parts.2)
    (bindCoverage_eval front fit pointer route cert access seed d tr) kept
  exact (congrArg (ExchangeResult front fit pointer route cert access seed q.2.1 q.2.2 parts.2)
    step).mpr (child_eval front fit pointer route cert access seed q.2.1 q.2.2 parts.2)

end Layout

section Report

variable {committed : CommittedFront} {queries : FrontOracles B committed.stage}
    (setup : FrontSetup committed queries)
    (configuration : setup.bridge.bytecode.configuration =
      setup.placed.frame.registration.configuration)
    (pointer : ℕ → ℕ) (route : Family → ℕ → ℕ) (seed : B.Data)
    (split : committed.stage.Split)
    (sparse : SparseOutput committed.stage.Stage (committed.stage.sparseShape split).drawCount)
    (output : HostOutput (outerShape setup.bridge.logT)
      (Prologue.ofSparse queries split sparse).batch.shapes)

/-- The schedule can be fixed before the sparse draw and joint outer report. -/
def moves : Moves :=
  plannedMoves setup.bridge.admitted setup.placed.frame setup.reservation
    committed.stage.plan.layout committed.stage.levels.nonterminalCount

set_option maxRecDepth 8192 in
set_option maxHeartbeats 800000 in
/-- The post-report continuation on the original or extended bundle. -/
def afterReport : Script B .empty Unit (moves setup).spec :=
  let r := setup.rebind split sparse output
  let fit := CoverageJoin.reboundShape setup configuration split sparse output
  CoverageJoin.align (schedule r.layout seed)
    (bindCoverage r.layout fit pointer route r.certificate r.access seed)

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
/-- The source comparison and the slot statement refer to one joint report.
Transport the transcript only across the derived public dimensions. -/
def AtReport (d : B.Data) (tr : OracleTranscript (moves setup).spec) (out : Outcome) : Prop :=
  let r := setup.rebind split sparse output
  let view := r.order.registeredView
  let batch := Prologue.ofSparse queries split sparse
  let result := batch.finish (logT := setup.bridge.logT) output
  let fit := CoverageJoin.reboundShape setup configuration split sparse output
  let same : actualSpec r.layout = (moves setup).spec := schedule r.layout seed
  let wire := (congrArg (fun w => OracleTranscript w) same).mpr tr
  List.ofFn r.plan.source = result.endpoints.sources ∧
    r.plan.hasIncrement = setup.bridge.straddleLoad ∧
    view.composition = Integer.Records.preparedComposition committed.stage.plan.layout.capacities ∧
    List.ofFn view.registration.endpoint = result.endpoints.native.filterMap HostedProofs.primitive ∧
    view.registration.endpointValues = result.endpoints.values ∧
    r.layout.front.slots = slotInput (domain := ⟨setup.bridge.logT⟩)
      (shapes := batch.batch.shapes) output ∧
    Evaluated r.layout fit pointer route r.certificate r.access seed d wire out

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
theorem afterReport_eval (d : B.Data) (tr : OracleTranscript (moves setup).spec) :
    AtReport setup configuration pointer route seed split sparse output d tr
      ((afterReport setup configuration pointer route seed split sparse output).eval d tr) := by
  unfold AtReport
  intro r view batch result fit same wire
  have order := (setup.order_exists split sparse output).choose_spec
  have report := setup.registered_output split sparse output
  refine ⟨order.1, order.2.1, r.order.registeredView_composition.trans setup.sources,
    report.1, report.2.1, report.2.2, ?_⟩
  have step := CoverageJoin.align_eval same
    (bindCoverage r.layout fit pointer route r.certificate r.access seed) d tr
  exact (congrArg (Evaluated r.layout fit pointer route r.certificate r.access seed d wire)
    step).mpr (evaluated r.layout fit pointer route r.certificate r.access seed d wire)

end Report

set_option maxRecDepth 8192 in
set_option maxHeartbeats 800000 in
/-- The compatible host supplies configuration agreement. The actual datum
at this cut suffices for the dimension proof, including on rejected wires. -/
theorem at_host {input : FrontPacking} {valid : input.ReaderValid} {arithmetic : input.Arithmetic}
    {queries : FrontOracles B (input.front valid arithmetic).stage}
    (host : input.Host valid arithmetic queries) (pointer : ℕ → ℕ) (route : Family → ℕ → ℕ)
    (split : (input.front valid arithmetic).stage.Split)
    (sparse : SparseOutput (input.front valid arithmetic).stage.Stage
      ((input.front valid arithmetic).stage.sparseShape split).drawCount)
    (output : HostOutput (outerShape host.setup.bridge.logT)
      (Prologue.ofSparse queries split sparse).batch.shapes)
    (d : B.Data) (tr : OracleTranscript (moves host.setup).spec) :
    let setup := host.setup
    let fit := CoverageJoin.host_configuration host
    AtReport setup fit pointer route d split sparse output d tr
      ((afterReport setup fit pointer route d split sparse output).eval d tr) :=
  afterReport_eval host.setup (CoverageJoin.host_configuration host) pointer route d
    split sparse output d tr

end ReboundCoverage

end IntegerHost

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
