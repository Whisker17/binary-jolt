import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.LiveReply
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.AdmittedShape

/-!
# The epoch-1 crossing exchange through the slot return

Reservation selects the wire, including for idle families. Only a preceding
load draws a separate triple. The final triple and the lane pair form one
ordered draw before the native multiplier and the shared gather multiplier.
The successful continuation receives the configured slot output indexed by
the selections just made. A failed value check has no further interaction.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration.GroupedSlots

open Interactive Interaction OracleComp PFunctor Verifier Verifier.Transcript Router.Cycles
open Spec.Epoch1 (PlacedHeader)
open Straddle (Family ValueFields)
open Router.Slots
open FinalGather (History)
open Commitment (Closing closingSpec closingReply bothReplies branchTranscript)

variable {a : Admitted} {B D : OracleBundle} {v : Reduce.Cycles.TableView a B} {Y : Type}
    {q : OracleProtocolSpec}

/-- Without crossings, an earlier M reservation alone selects the prefix. -/
def bare (f : PlacedHeader) : OracleProtocolSpec :=
  if f.placement.integer.isSome then Virtual.batchProtocolSpec (families f).exitShape
  else Virtual.nilProtocolSpec

/-- The continuation belongs inside the successful message branches.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`,
`crates/binary-jolt-verifier/src/grinding/phase.rs::PhaseGroups::straddle_gather` -/
def wire (f : PlacedHeader) (q : OracleProtocolSpec) : OracleProtocolSpec :=
  if f.ranks .load = 0 then
    if f.ranks .store = 0 then FreeM.append (bare f) (fun _ => q)
    else closingSpec f .store q
  else if f.ranks .store = 0 then closingSpec f .load q
  else oneSpec f .load (closingSpec f .store q)

@[reducible] instance bareUniform (f : PlacedHeader) : Choreo.HasUniformChallenges (bare f) := by
  unfold bare
  split
  · exact Virtual.batchUniformChallenges _
  · exact Virtual.nilUniformChallenges

@[reducible] instance wireUniform (f : PlacedHeader) (q : OracleProtocolSpec)
    [u : Choreo.HasUniformChallenges q] : Choreo.HasUniformChallenges (wire f q) := by
  unfold wire
  split
  · split
    · exact @Choreo.HasUniformChallenges.append (bare f) (fun _ => q) (bareUniform f) (fun _ => u)
    · exact Commitment.closingSpecUniform f .store q
  · split
    · exact Commitment.closingSpecUniform f .load q
    · exact @oneUniform f .load (closingSpec f .store q)
        (Commitment.closingSpecUniform f .store q)

section Masks

variable (f : PlacedHeader) (tail : OracleProtocolSpec)

theorem wire_neither (l : f.ranks .load = 0) (s : f.ranks .store = 0) :
    wire f tail = FreeM.append (bare f) (fun _ => tail) := by
  rw [wire, ite_eq_left l, ite_eq_left s]

theorem wire_store (l : f.ranks .load = 0) (s : f.ranks .store ≠ 0) :
    wire f tail = closingSpec f .store tail := by
  rw [wire, ite_eq_left l, ite_eq_right s]

theorem wire_load (l : f.ranks .load ≠ 0) (s : f.ranks .store = 0) :
    wire f tail = closingSpec f .load tail := by
  rw [wire, ite_eq_right l, ite_eq_left s]

theorem wire_both (l : f.ranks .load ≠ 0) (s : f.ranks .store ≠ 0) :
    wire f tail = oneSpec f .load (closingSpec f .store tail) := by
  rw [wire, ite_eq_right l, ite_eq_right s]

/-- Neither plain slots nor M-only slots have a memory exit. -/
theorem bare_exit (l : f.ranks .load = 0) (s : f.ranks .store = 0) :
    (families f).exitShape.memory = false ∧ (families f).exitShape.fieldCount = 0 := by
  rw [families, cycleFamilies_exit]
  simp [memoryExitShape, portGeometry, l, s, VirtualOperands.ExitShape.slots,
    VirtualOperands.ExitShape.fieldCount]

/-- No value points or coefficient vectors are recorded on this branch. -/
def absentSelections (l : f.ranks .load = 0) (s : f.ranks .store = 0) : Selections f :=
  ⟨⟨none, by simp [portGeometry, l]⟩, ⟨none, by simp [portGeometry, s]⟩⟩

end Masks

/-- The registered list contains the original provider, then trace and RAM
for each selected family in wire order. -/
abbrev Gs (p : Placement v) (n : Memory.Bytecode.NativeConfiguration a)
    (c : Closing p) (xs : Selections p.frame) :=
  (register c.first (Placed.fixed p n c.route) xs).gathers

variable (p : Placement v) (n : Memory.Bytecode.NativeConfiguration a) (c : Closing p)

/-- The absence proofs fix the empty crossing suffix without inspecting M. -/
theorem bare_gathers (l : p.frame.ranks .load = 0) (s : p.frame.ranks .store = 0) :
    Gs p n c (absentSelections p.frame l s) = c.first.provider.toList.flatMap Join.Provider.gathers := by
  rewrite [Gs, gather_order]
  exact List.append_nil _

/-- The callback must be defined for every selection. Every occupied history
ends in a trace/RAM pair, even if its census has no live records. -/
theorem nonempty (occupied : p.frame.ranks .load ≠ 0 ∨ p.frame.ranks .store ≠ 0)
    (xs : Selections p.frame) : Gs p n c xs ≠ [] := by
  rcases FinalGather.histories xs with off | ⟨f, h, last, rfl⟩
  · exact (occupied.elim (fun nz => nz off.1) (fun nz => nz off.2)).elim
  · unfold Gs
    rw [h.registered]
    simp

theorem result_eq (occupied : p.frame.ranks .load ≠ 0 ∨ p.frame.ranks .store ≠ 0)
    (xs : Selections p.frame) :
    ActualGather.Result p = SlotResult a p.frame (Gs p n c xs) := by
  cases eq : Gs p n c xs with
  | nil => exact (nonempty p n c occupied xs eq).elim
  | cons => rfl

/-- Convert the entire virtual result, keeping the pending claim, exits and folds. -/
def resume (occupied : p.frame.ranks .load ≠ 0 ∨ p.frame.ranks .store ≠ 0)
    (k : ∀ xs : Selections p.frame, SlotResult a p.frame (Gs p n c xs) → Script B D Y q)
    (xs : Selections p.frame) (r : ActualGather.Result p) : Script B D Y q :=
  k xs (cast (result_eq p n c occupied xs) r)

/-- No provider can remain when M is absent. In particular this supplies
the premise for any closing context built with noM. -/
theorem active_of_absent (absent : p.frame.placement.integer.isSome = false) :
    ∀ u ∈ c.first.provider, u.gathers ≠ [] := by
  have off := c.first.present.trans absent
  cases hp : c.first.provider with
  | none => simp
  | some u => rw [hp] at off; cases off

/-- An actual coverage output supplies a nonempty M prefix, even without
either crossing reservation. -/
theorem coverage_prefix {bridge : Integer.Bridge.BridgeView B}
    {placed : Placement (Integer.Bridge.committedTable bridge)} (front : IntegerLayout placed)
    (pointer : ℕ → ℕ) (cov : Coverage bridge) :
    ((fromM front pointer cov).provider.toList.flatMap Join.Provider.gathers) ≠ [] := by
  have active := AdmittedShape.coverage_active front pointer cov
  simp only [fromM, Option.toList_some, List.flatMap_singleton]
  exact active _ (Option.mem_def.mpr rfl)

/-- Nonemptiness is needed only for the earlier provider. Coverage supplies it
through `AdmittedShape.coverage_active`. -/
theorem bare_spec (active : ∀ u ∈ c.first.provider, u.gathers ≠ [])
    (l : p.frame.ranks .load = 0) (s : p.frame.ranks .store = 0) :
    Virtual.configuredProtocolSpec (families p.frame).exitShape
      (Gs p n c (absentSelections p.frame l s)) = bare p.frame := by
  rw [bare_gathers, bare, ← c.first.present]
  cases hp : c.first.provider with
  | none => rfl
  | some u =>
    have nz := active u (Option.mem_def.mpr hp)
    rw [Option.toList_some, List.flatMap_cons, List.flatMap_nil, List.append_nil]
    cases h : u.gathers with
    | nil => exact (nz h).elim
    | cons => rfl

/-- Transport only the wire index. The return type still names the actual gathers. -/
def align {r t : OracleProtocolSpec} (eq : r = t) (script : Script B D Y t) : Script B D Y r :=
  cast (congrArg (Script B D Y) eq.symm) script

def pull {r t : OracleProtocolSpec} (eq : r = t) (tr : OracleTranscript r) : OracleTranscript t :=
  cast (congrArg (fun spec => OracleTranscript spec) eq) tr

theorem align_eval {r t : OracleProtocolSpec} (eq : r = t) (script : Script B D Y t)
    (data : B.Data) (tr : OracleTranscript r) :
    (align eq script).eval data tr = script.eval data (pull eq tr) := by
  cases eq
  rfl

/-- The configured call includes the empty-gather exit guard.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def slots (xs : Selections p.frame) :
    Script B B (SlotResult a p.frame (Gs p n c xs))
      (Virtual.configuredProtocolSpec (families p.frame).exitShape (Gs p n c xs)) :=
  Virtual.configuredProtocol ⟨a.logT⟩ c.routing (families p.frame).exitShape (Gs p n c xs) c.input

/-- Counting and oracle preservation apply to the nil and M-only paths too,
without any assumption on the ordered verifier checks. -/
theorem slots_eval (xs : Selections p.frame) (data : B.Data)
    (t : OracleTranscript (Virtual.configuredProtocolSpec (ActualGather.exitOf p) (Gs p n c xs))) :
    let r := (slots p n c xs).eval data t
    r.2.2 = data ∧ Native.Counted (domain := ⟨a.logT⟩) (exit := ActualGather.exitOf p)
      (Gs p n c xs) r.2.1 :=
  Native.eval_slots c.routing (ActualGather.exitOf p) (Gs p n c xs) c.input data t

variable (active : ∀ u ∈ c.first.provider, u.gathers ≠ [])
    (stop : Script B D Y OracleProtocolSpec.done)
    (k : ∀ xs : Selections p.frame, SlotResult a p.frame (Gs p n c xs) → Script B D Y q)

include active in
theorem wire_configured (l : p.frame.ranks .load = 0) (s : p.frame.ranks .store = 0) :
    wire p.frame q = FreeM.append (Virtual.configuredProtocolSpec (families p.frame).exitShape
      (Gs p n c (absentSelections p.frame l s))) (fun _ => q) := by
  rw [wire_neither p.frame q l s, bare_spec p n c active l s]

/-- Run slots once. Only the branch without a crossing starts a fresh slot
batch. On the other branches the closing reply already owns the batch. -/
def run : Script B D Y (wire p.frame q) :=
  if l : p.frame.ranks .load = 0 then
    if s : p.frame.ranks .store = 0 then
      let xs := absentSelections p.frame l s
      align (wire_configured (q := q) p n c active l s) ((slots p n c xs).bind (k xs))
    else
      align (wire_store p.frame q l s)
        (closingReply p n c (.storeOnly l s) stop (resume p n c (.inr s) k))
  else if s : p.frame.ranks .store = 0 then
    align (wire_load p.frame q l s)
      (closingReply p n c (.loadOnly l s) stop (resume p n c (.inl l) k))
  else
    align (wire_both p.frame q l s) (bothReplies p n c stop (resume p n c (.inl l) k) l s)

/-- Only the successful cut exposes a selection and its full indexed output. -/
abbrev Return (p : Placement v) (n : Memory.Bytecode.NativeConfiguration a) (c : Closing p) :=
  Option (Σ xs : Selections p.frame, SlotResult a p.frame (Gs p n c xs))

/-- A concrete cut immediately before cycles. All earlier checks stay on the script. -/
def cut : Script B B (Return p n c) (wire p.frame OracleProtocolSpec.done) :=
  run p n c active (Choreo.done none (OracleMap.id B))
    (fun xs r => Choreo.done (some ⟨xs, r⟩) (OracleMap.id B))

section Branches

/-- Only the wire index is transported. The continuation sees the return
and oracle datum of the configured call, including on failed slot checks. -/
theorem run_eval_neither (l : p.frame.ranks .load = 0) (s : p.frame.ranks .store = 0)
    (data : B.Data) (tr : OracleTranscript (wire p.frame q)) :
    let xs := absentSelections p.frame l s
    (run p n c active stop k).eval data tr =
      ((slots p n c xs).bind (k xs)).eval data (pull (wire_configured (q := q) p n c active l s) tr) := by
  intro xs
  rewrite [run, dite_eq_left l, dite_eq_left s]
  exact align_eval _ _ _ _

theorem run_eval_store (l : p.frame.ranks .load = 0) (s : p.frame.ranks .store ≠ 0)
    (data : B.Data) (tr : OracleTranscript (wire p.frame q)) :
    (run p n c active stop k).eval data tr =
      (closingReply p n c (.storeOnly l s) stop (resume p n c (.inr s) k)).eval
        data (pull (wire_store p.frame q l s) tr) := by
  rewrite [run, dite_eq_left l, dite_eq_right s]
  exact align_eval _ _ _ _

theorem run_eval_load (l : p.frame.ranks .load ≠ 0) (s : p.frame.ranks .store = 0)
    (data : B.Data) (tr : OracleTranscript (wire p.frame q)) :
    (run p n c active stop k).eval data tr =
      (closingReply p n c (.loadOnly l s) stop (resume p n c (.inl l) k)).eval
        data (pull (wire_load p.frame q l s) tr) := by
  rewrite [run, dite_eq_right l, dite_eq_left s]
  exact align_eval _ _ _ _

theorem run_eval_both (l : p.frame.ranks .load ≠ 0) (s : p.frame.ranks .store ≠ 0)
    (data : B.Data) (tr : OracleTranscript (wire p.frame q)) :
    (run p n c active stop k).eval data tr =
      (bothReplies p n c stop (resume p n c (.inl l) k) l s).eval
        data (pull (wire_both p.frame q l s) tr) := by
  rewrite [run, dite_eq_right l, dite_eq_right s]
  exact align_eval _ _ _ _

/-- On the branch with no crossings the split is exactly at the end of
the configured slot call, including the native-only proof-shape guard. -/
theorem neither_eval (l : p.frame.ranks .load = 0) (s : p.frame.ranks .store = 0)
    (data : B.Data) (tr : OracleTranscript (wire p.frame q)) :
    let xs := absentSelections p.frame l s
    let spec := Virtual.configuredProtocolSpec (ActualGather.exitOf p) (Gs p n c xs)
    let t := pull (wire_configured (q := q) p n c active l s) tr
    let parts := Generic.Transcript.split spec (fun _ => q) t
    let slot := (slots p n c xs).eval data parts.1
    let later := (k xs slot.2.1).eval data parts.2
    (run p n c active stop k).eval data tr = (slot.1 ++ later.1, later.2) := by
  intro xs spec t parts slot later
  have joined : Generic.Transcript.append spec (fun _ => q) parts.1 parts.2 = t :=
    Generic.Transcript.append_split spec (fun _ => q) t
  have same : slot.2.2 = data := (slots_eval p n c xs data parts.1).1
  have bind : ((slots p n c xs).bind (k xs)).eval data
      (Generic.Transcript.append spec (fun _ => q) parts.1 parts.2) =
        (slot.1 ++ ((k xs slot.2.1).eval slot.2.2 parts.2).1,
          ((k xs slot.2.1).eval slot.2.2 parts.2).2) :=
    Choreo.eval_bind (slots p n c xs) (k xs) data parts.1 parts.2
  rewrite [joined, same] at bind
  exact (run_eval_neither p n c active stop k l s data tr).trans bind

end Branches

variable {f : Family} (h : History p.frame f)
    (next : Selections p.frame → ActualGather.Result p → Script B D Y q)

/-- At the successful last vector the grouped evaluation is exactly the
split slot evaluation followed by the caller, with no acceptance hypothesis. -/
theorem closing_eval (x : Point p.frame f) (m : Message f) (sent : ValueFields F128)
    (good : decode f m = some sent) (data : B.Data) (z : ActualGather.Five)
    (t : OracleTranscript (ActualGather.Unread (ActualGather.exitOf p)))
    (rest : OracleTranscript q) :
    let u := Commitment.decodedReply p n c h x m sent good
    let suffix := Generic.Transcript.append (ActualGather.Unread (ActualGather.exitOf p))
      (fun _ => q) t rest
    let slot := (u.slots (u.sample (ActualGather.triple z))).eval data ⟨ActualGather.lanes z, t⟩
    let later := (next (u.selections (ActualGather.triple z)) slot.2.1).eval data rest
    (closingReply p n c h stop next).eval data
        ⟨x, m, branchTranscript (Commitment.closingChild (ActualGather.exitOf p) q) good ⟨z, suffix⟩⟩ =
      (slot.1 ++ later.1, later.2) ∧
    slot.2.2 = data ∧ slot.2.1.claims.laneCoefficients = ActualGather.lanes z ∧
    slot.2.1.count = (Gs p n c (u.selections (ActualGather.triple z))).length := by
  exact And.intro
    ((Commitment.closingReply_eval p n c h stop next x m sent good data
      ⟨z, Generic.Transcript.append (ActualGather.Unread (ActualGather.exitOf p)) (fun _ => q) t rest⟩).trans
      ((Commitment.decodedReply p n c h x m sent good).resume_eval stop next data z t rest).1)
    ((Commitment.decodedReply p n c h x m sent good).slot_eval data z t).2

section Both

variable (l : p.frame.ranks .load ≠ 0) (s : p.frame.ranks .store ≠ 0)

private theorem load_child (x : Point p.frame .load) (m : Message .load)
    (answer : Option (ValueFields F128)) (checked : decode .load m = answer)
    (data : B.Data) (tr : OracleTranscript (afterSpec (closingSpec p.frame .store q) answer)) :
    let store := fun prior : Sample p.frame .load =>
      closingReply p n c (.both l s prior) stop next
    (bothReplies p n c stop next l s).eval data
        ⟨x, m, branchTranscript (afterSpec (closingSpec p.frame .store q)) checked tr⟩ =
      (afterMessage stop store x m answer checked).eval data tr := by
  subst answer
  intro store
  let src := Placed.fixed p n c.route
  exact (Commitment.tripleReply_eval p n .load stop store src data ⟨x, m, tr⟩).trans
    (one_eval p src stop store x m data tr)

/-- A bad first load never draws a triple or reaches the store. -/
theorem first_reject (x : Point p.frame .load) (m : Message .load)
    (bad : decode .load m = none) (data : B.Data) :
    (bothReplies p n c stop next l s).eval data
        ⟨x, m, branchTranscript (afterSpec (closingSpec p.frame .store q)) bad ⟨⟩⟩ =
      (Choreo.check "misaligned value identity" false stop).eval data ⟨⟩ :=
  load_child p n c stop next l s x m none bad data ⟨⟩

/-- The earlier triple is attached to this load, even if the store rejects. -/
theorem first_accept (x : Point p.frame .load) (m : Message .load) (sent : ValueFields F128)
    (good : decode .load m = some sent) (coeff : ActualGather.Triple)
    (data : B.Data) (tr : OracleTranscript (closingSpec p.frame .store q)) :
    (bothReplies p n c stop next l s).eval data
        ⟨x, m, branchTranscript (afterSpec (closingSpec p.frame .store q)) good ⟨coeff, tr⟩⟩ =
      (closingReply p n c (.both l s ⟨x, m, sent, good, coeff⟩) stop next).eval data tr :=
  load_child p n c stop next l s x m (some sent) good data ⟨coeff, tr⟩

/-- A checked load can be followed by a failing store. The only coefficients
in this transcript are the earlier load triple. -/
theorem second_reject (x : Point p.frame .load) (m : Message .load) (sent : ValueFields F128)
    (good : decode .load m = some sent) (coeff : ActualGather.Triple)
    (y : Point p.frame .store) (msg : Message .store) (bad : decode .store msg = none)
    (data : B.Data) :
    let tail := branchTranscript (Commitment.closingChild (ActualGather.exitOf p) q) bad ⟨⟩
    let tr := branchTranscript (afterSpec (closingSpec p.frame .store q)) good ⟨coeff, y, msg, tail⟩
    let out := (bothReplies p n c stop next l s).eval data ⟨x, m, tr⟩
    out = (Choreo.check "misaligned value identity" false stop).eval data ⟨⟩ ∧
      out.1.all Choreo.VerifierCheck.holds = false := by
  intro tail tr out
  have rejected := Commitment.closingReply_reject p n c (.both l s ⟨x, m, sent, good, coeff⟩)
    stop next y msg bad data
  have start := first_accept p n c stop next l s x m sent good coeff data ⟨y, msg, tail⟩
  have eq : out = (Choreo.check "misaligned value identity" false stop).eval data ⟨⟩ :=
    start.trans rejected.1
  exact ⟨eq, by rewrite [eq]; rfl⟩

end Both

/-- Either the value identity stopped the exchange, or the complete configured
slot evaluation precedes the continuation. Slot checks need not have passed. -/
def Evaluated (data : B.Data) (out : List Choreo.VerifierCheck × Y × D.Data) : Prop :=
  (out = (Choreo.check "misaligned value identity" false stop).eval data ⟨⟩ ∧
    out.1.all Choreo.VerifierCheck.holds = false) ∨
  ∃ (xs : Selections p.frame)
      (t : OracleTranscript (Virtual.configuredProtocolSpec (ActualGather.exitOf p) (Gs p n c xs)))
      (rest : OracleTranscript q),
    let slot := (slots p n c xs).eval data t
    let later := (k xs slot.2.1).eval slot.2.2 rest
    out = (slot.1 ++ later.1, later.2)

private theorem eval_slots (xs : Selections p.frame) (data : B.Data)
    (tr : OracleTranscript (FreeM.append
      (Virtual.configuredProtocolSpec (ActualGather.exitOf p) (Gs p n c xs)) (fun _ => q))) :
    Evaluated p n c stop k data (((slots p n c xs).bind (k xs)).eval data tr) := by
  let spec := Virtual.configuredProtocolSpec (ActualGather.exitOf p) (Gs p n c xs)
  obtain ⟨t, rest, rfl⟩ : ∃ u v, Generic.Transcript.append spec (fun _ => q) u v = tr :=
    ⟨_, _, Generic.Transcript.append_split _ _ tr⟩
  exact Or.inr ⟨xs, t, rest, Choreo.eval_bind (slots p n c xs) (k xs) data t rest⟩

private theorem cast_result {A X R : Type} (r : A × X × R) (eq : X = X) :
    r = (r.1, cast eq r.2.1, r.2.2) := rfl

private theorem configured_batch (gs : List (Virtual.RoutedGather B)) (nz : gs ≠ [])
    (eq : ActualGather.Result p = SlotResult a p.frame gs)
    (data : B.Data) (tr : OracleTranscript (Virtual.batchProtocolSpec (ActualGather.exitOf p))) :
    let batch := Virtual.batchProtocol ⟨a.logT⟩ c.routing gs (ActualGather.exitOf p) c.input
    let r := batch.eval data tr
    ∃ t : OracleTranscript (Virtual.configuredProtocolSpec (ActualGather.exitOf p) gs),
      (Virtual.configuredProtocol ⟨a.logT⟩ c.routing (ActualGather.exitOf p) gs c.input).eval data t =
        (r.1, cast eq r.2.1, r.2.2) := by
  cases gs with
  | nil => exact (nz rfl).elim
  | cons =>
    intro batch r
    exact ⟨tr, cast_result r eq⟩

private theorem child_cases (spec : Option (ValueFields F128) → OracleProtocolSpec)
    (answer : Option (ValueFields F128)) (t : OracleTranscript (spec answer)) :
    (∃ (bad : answer = none) (u : OracleTranscript (spec none)), t = branchTranscript spec bad u) ∨
    ∃ (sent : ValueFields F128) (ok : answer = some sent) (u : OracleTranscript (spec (some sent))),
      t = branchTranscript spec ok u := by
  cases answer with
  | none => exact Or.inl ⟨rfl, t, rfl⟩
  | some sent => exact Or.inr ⟨sent, rfl, t, rfl⟩

private theorem resume_slot (occ : p.frame.ranks .load ≠ 0 ∨ p.frame.ranks .store ≠ 0)
    (xs : Selections p.frame) (data : B.Data)
    (t : OracleTranscript (Virtual.configuredProtocolSpec (ActualGather.exitOf p) (Gs p n c xs)))
    (rest : OracleTranscript q) (r : List Choreo.VerifierCheck × ActualGather.Result p × B.Data)
    (same : (slots p n c xs).eval data t = (r.1, cast (result_eq p n c occ xs) r.2.1, r.2.2)) :
    let later := (resume p n c occ k xs r.2.1).eval data rest
    Evaluated p n c stop k data (r.1 ++ later.1, later.2) := by
  intro later
  refine Or.inr ⟨xs, t, rest, ?_⟩
  intro actual out
  unfold out actual
  rewrite [(slots_eval p n c xs data t).1, same]
  rfl

private theorem batch_result (occ : p.frame.ranks .load ≠ 0 ∨ p.frame.ranks .store ≠ 0)
    (xs : Selections p.frame) (data : B.Data)
    (tr : OracleTranscript (Virtual.batchProtocolSpec (ActualGather.exitOf p)))
    (rest : OracleTranscript q) (r : List Choreo.VerifierCheck × ActualGather.Result p × B.Data)
    (eq : r = (Virtual.batchProtocol ⟨a.logT⟩ c.routing (Gs p n c xs)
      (ActualGather.exitOf p) c.input).eval data tr) :
    let later := (resume p n c occ k xs r.2.1).eval data rest
    Evaluated p n c stop k data (r.1 ++ later.1, later.2) := by
  have via := configured_batch p c (Gs p n c xs) (nonempty p n c occ xs)
    (result_eq p n c occ xs) data tr
  dsimp only at via
  rewrite [← eq] at via
  obtain ⟨t, same⟩ := via
  exact resume_slot p n c stop k occ xs data t rest r same

private theorem closing_result (occ : p.frame.ranks .load ≠ 0 ∨ p.frame.ranks .store ≠ 0)
    (data : B.Data) (tr : OracleTranscript (closingSpec p.frame f q)) :
    Evaluated p n c stop k data
      ((closingReply p n c h stop (resume p n c occ k)).eval data tr) := by
  obtain ⟨x, m, t⟩ := tr
  rcases child_cases (Commitment.closingChild (ActualGather.exitOf p) q) (decode f m) t with
    ⟨bad, u, rfl⟩ | ⟨sent, good, u, rfl⟩
  · cases u
    exact Or.inl (Commitment.closingReply_reject p n c h stop (resume p n c occ k) x m bad data)
  · obtain ⟨z, tail⟩ := u
    obtain ⟨t, rest, rfl⟩ : ∃ r v, Generic.Transcript.append (ActualGather.Unread (ActualGather.exitOf p))
        (fun _ => q) r v = tail := ⟨_, _, Generic.Transcript.append_split _ _ tail⟩
    have ev := closing_eval p n c stop h (resume p n c occ k) x m sent good data z t rest
    refine (congrArg (Evaluated p n c stop k data) ev.1).mpr ?_
    refine batch_result p n c stop k occ
      ((Commitment.decodedReply p n c h x m sent good).selections (ActualGather.triple z))
      data ⟨ActualGather.lanes z, t⟩ rest
      (((Commitment.decodedReply p n c h x m sent good).slots
        ((Commitment.decodedReply p n c h x m sent good).sample (ActualGather.triple z))).eval
          data ⟨ActualGather.lanes z, t⟩) ?_
    rfl

private theorem both_result (l : p.frame.ranks .load ≠ 0) (s : p.frame.ranks .store ≠ 0)
    (data : B.Data) (tr : OracleTranscript (oneSpec p.frame .load (closingSpec p.frame .store q))) :
    Evaluated p n c stop k data ((bothReplies p n c stop (resume p n c (.inl l) k) l s).eval data tr) := by
  obtain ⟨x, m, t⟩ := tr
  rcases child_cases (afterSpec (closingSpec p.frame .store q)) (decode .load m) t with
    ⟨bad, u, rfl⟩ | ⟨sent, good, u, rfl⟩
  · cases u
    have eq := first_reject p n c stop (resume p n c (.inl l) k) l s x m bad data
    exact Or.inl ⟨eq, by rewrite [eq]; rfl⟩
  · obtain ⟨coeff, rest⟩ := u
    rewrite [first_accept p n c stop (resume p n c (.inl l) k) l s x m sent good coeff data rest]
    exact closing_result p n c stop k (.both l s ⟨x, m, sent, good, coeff⟩) (.inl l) data rest

/-- Complete evaluation at an arbitrary transcript. Only successfully decoded
branches supply a slot transcript. The continuation keeps the original suffix. -/
theorem run_eval (data : B.Data) (tr : OracleTranscript (wire p.frame q)) :
    Evaluated p n c stop k data ((run p n c active stop k).eval data tr) := by
  by_cases l : p.frame.ranks .load = 0
  · by_cases s : p.frame.ranks .store = 0
    · rewrite [run_eval_neither p n c active stop k l s data tr]
      exact eval_slots p n c stop k (absentSelections p.frame l s) data _
    · rewrite [run_eval_store p n c active stop k l s data tr]
      exact closing_result p n c stop k (.storeOnly l s) (.inr s) data _
  · by_cases s : p.frame.ranks .store = 0
    · rewrite [run_eval_load p n c active stop k l s data tr]
      exact closing_result p n c stop k (.loadOnly l s) (.inl l) data _
    · rewrite [run_eval_both p n c active stop k l s data tr]
      exact both_result p n c stop k l s data _

/-- The concrete cut returns the exact dependent pair, even if some check
inside the slot batch is false. Rejection at a value message returns none. -/
theorem cut_eval (data : B.Data) (tr : OracleTranscript (wire p.frame OracleProtocolSpec.done)) :
    let out := (cut p n c active).eval data tr
    out = ([⟨"misaligned value identity", false⟩], none, data) ∨
    ∃ (xs : Selections p.frame)
        (t : OracleTranscript (Virtual.configuredProtocolSpec (ActualGather.exitOf p) (Gs p n c xs))),
      let slot := (slots p n c xs).eval data t
      out = (slot.1, some ⟨xs, slot.2.1⟩, data) ∧
        Native.Counted (domain := ⟨a.logT⟩) (exit := ActualGather.exitOf p)
          (Gs p n c xs) slot.2.1 := by
  intro out
  let stop : Script B B (Return p n c) OracleProtocolSpec.done := Choreo.done none (OracleMap.id B)
  let k : ∀ xs : Selections p.frame, SlotResult a p.frame (Gs p n c xs) →
      Script B B (Return p n c) OracleProtocolSpec.done :=
    fun xs r => Choreo.done (some ⟨xs, r⟩) (OracleMap.id B)
  rcases run_eval p n c active stop k data tr with ⟨eq, _⟩ | ⟨xs, t, rest, eq⟩
  · exact Or.inl eq
  · cases rest
    refine Or.inr ⟨xs, t, ?_⟩
    intro slot
    have step : out = (slot.1 ++ [], some ⟨xs, slot.2.1⟩, slot.2.2) := eq
    have facts := slots_eval p n c xs data t
    have kept : slot.2.2 = data := facts.1
    rw [List.append_nil, kept] at step
    exact ⟨step, facts.2⟩

section Support

open Commitment (LiveReads liveMessage replyFields decodedReply closingChild)

private theorem align_support {r t : OracleProtocolSpec} (eq : r = t) (script : Script B D Y t)
    (d : B.Data) (ok : Bool) :
    ∀ obs ∈ support ((align eq script).jointRunAux () d ok),
      ∃ child ∈ support (script.jointRunAux () d ok),
        pull eq obs.1 = child.1 ∧ obs.2 = child.2 := by
  cases eq
  exact fun obs supported => ⟨obs, supported, rfl, rfl⟩

variable {d : B.Data} {rs : List Rv64i.StraddleRecord}

/-- No crossing consumes a move or changes the incoming flag. -/
theorem neither_forward (l : p.frame.ranks .load = 0) (s : p.frame.ranks .store = 0)
    (data : B.Data) (ok : Bool) :
    ∀ obs ∈ support ((run p n c active stop k).jointRunAux () data ok),
      let xs := absentSelections p.frame l s
      ⟨pull (wire_configured (q := q) p n c active l s) obs.1, obs.2⟩ ∈
        support (((slots p n c xs).bind (k xs)).jointRunAux () data ok) := by
  intro obs supported xs
  rewrite [run, dite_eq_left l, dite_eq_left s] at supported
  obtain ⟨child, kept, tr, out⟩ := align_support (wire_configured (q := q) p n c active l s)
    ((slots p n c xs).bind (k xs)) data ok obs supported
  rewrite [tr, out]
  exact kept

/-- A lone load goes straight to the five-coordinate draw. Support keeps
the same outcome even with an incoming false flag. -/
theorem load_forward (l : p.frame.ranks .load ≠ 0) (s : p.frame.ranks .store = 0)
    (hr : LiveReads p n d rs) (ok : Bool) :
    ∀ obs ∈ support ((run p n c active stop k).jointRunAux () d ok),
      ∃ x, ∃ good : decode .load (liveMessage p n .load x d) = some (replyFields p n .load x d),
        let u := decodedReply p n c (.loadOnly l s) x (liveMessage p n .load x d)
          (replyFields p n .load x d) good
        ∃ child ∈ support ((u.retained (resume p n c (.inl l) k)).jointRunAux () d ok),
          pull (wire_load p.frame q l s) obs.1 =
            ⟨x, u.msg, branchTranscript (closingChild (ActualGather.exitOf p) q) good child.1⟩ ∧
          obs.2 = child.2 := by
  intro obs supported
  rewrite [run, dite_eq_right l, dite_eq_left s] at supported
  let next := resume p n c (.inl l) k
  obtain ⟨original, atLoad, tr, out⟩ := align_support (wire_load p.frame q l s)
    (closingReply p n c (.loadOnly l s) stop next) d ok obs supported
  obtain ⟨x, good, child, kept, rfl⟩ :=
    Commitment.closingReply_forward p n c (.loadOnly l s) stop next hr ok original atLoad
  exact ⟨x, good, child, kept, tr, out⟩

/-- Positive store capacity retains a fourth field even with zero live rows. -/
theorem store_forward (l : p.frame.ranks .load = 0) (s : p.frame.ranks .store ≠ 0)
    (hr : LiveReads p n d rs) (ok : Bool) :
    ∀ obs ∈ support ((run p n c active stop k).jointRunAux () d ok),
      ∃ x, ∃ good : decode .store (liveMessage p n .store x d) = some (replyFields p n .store x d),
        let u := decodedReply p n c (.storeOnly l s) x (liveMessage p n .store x d)
          (replyFields p n .store x d) good
        ((p.frame.census .store).live = 0 → u.msg ⟨3, by decide⟩ = 0) ∧
        ∃ child ∈ support ((u.retained (resume p n c (.inr s) k)).jointRunAux () d ok),
          pull (wire_store p.frame q l s) obs.1 =
            ⟨x, u.msg, branchTranscript (closingChild (ActualGather.exitOf p) q) good child.1⟩ ∧
          obs.2 = child.2 := by
  intro obs supported
  rewrite [run, dite_eq_left l, dite_eq_right s] at supported
  let next := resume p n c (.inr s) k
  obtain ⟨original, atStore, tr, out⟩ := align_support (wire_store p.frame q l s)
    (closingReply p n c (.storeOnly l s) stop next) d ok obs supported
  obtain ⟨x, good, idle, child, kept, rfl⟩ :=
    Commitment.storeOnly_forward p n c stop next l s hr ok original atStore
  exact ⟨x, good, idle, child, kept, tr, out⟩

/-- The supported store continuation keeps the load sampled on this very
transcript. No passing slot check is required or inferred. -/
theorem both_forward (l : p.frame.ranks .load ≠ 0) (s : p.frame.ranks .store ≠ 0)
    (hr : LiveReads p n d rs) (ok : Bool) :
    ∀ obs ∈ support ((run p n c active stop k).jointRunAux () d ok),
      ∃ x, ∃ hl : decode .load (liveMessage p n .load x d) = some (replyFields p n .load x d),
      ∃ coeff : ActualGather.Triple,
        let prior : Sample p.frame .load :=
          ⟨x, liveMessage p n .load x d, replyFields p n .load x d, hl, coeff⟩
        ∃ y, ∃ hs : decode .store (liveMessage p n .store y d) = some (replyFields p n .store y d),
          let u := decodedReply p n c (.both l s prior) y (liveMessage p n .store y d)
            (replyFields p n .store y d) hs
          ((p.frame.census .store).live = 0 → u.msg ⟨3, by decide⟩ = 0) ∧
          ∃ child ∈ support ((u.retained (resume p n c (.inl l) k)).jointRunAux () d ok),
            pull (wire_both p.frame q l s) obs.1 =
              ⟨x, prior.message, branchTranscript (afterSpec (closingSpec p.frame .store q)) hl
                ⟨coeff, y, u.msg, branchTranscript (closingChild (ActualGather.exitOf p) q)
                  hs child.1⟩⟩ ∧ obs.2 = child.2 := by
  intro obs supported
  rewrite [run, dite_eq_right l, dite_eq_right s] at supported
  let next := resume p n c (.inl l) k
  obtain ⟨original, atLoad, tr, out⟩ := align_support (wire_both p.frame q l s)
    (bothReplies p n c stop next l s) d ok obs supported
  obtain ⟨x, hl, coeff, y, hs, child, kept, rfl⟩ :=
    Commitment.bothReplies_forward p n c stop next l s hr ok original atLoad
  exact ⟨x, hl, coeff, y, hs, fun idle => Commitment.idle_store p n hr idle y,
    child, kept, tr, out⟩

end Support

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration.GroupedSlots
