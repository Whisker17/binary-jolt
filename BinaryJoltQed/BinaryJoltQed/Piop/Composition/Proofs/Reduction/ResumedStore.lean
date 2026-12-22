import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.BudgetSlots
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.FitCycles
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.GuardBases
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.MemoryCarry
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PaddedCycles
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.TailBudget

/-!
# The selected store continuation on original sheets

A decoded store closes the exchange alone or after a sampled load. The
closing vector completes the store registration and selects the native lanes. At the
returned slot value the two output casts compose to the single occupied
cast, so the original checked cycle tree applies on the very same wire.

The rate starts after slots and uses the compressed memory-through-opening
rows. Invalid cycle indicators and failed base tests use failure trees.
The remaining live hypotheses concern trace chunks and read separation.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.ResumedStore

open Interactive Interaction OracleComp PFunctor FreeM Verifier Verifier.Transcript
open Hosted Sumcheck Router.Cycles Ledger Ledger.Epoch1
open Spec.Epoch1 (Shape Instance)
open Straddle (Family ValueFields)
open Commitment (Bundle reader)
open CrossingRegistration
open CrossingRegistration.AdmittedShape (Auxiliary)
open CrossingRegistration.FinalGather (History)
open CrossingRegistration.ActualGather
open CrossingRegistration.ResumeCycles (placement localTail memoryTail)
open Router.Slots (Checked Errors)
open PathBudget (Fits atNode)
open BinaryDraws (price)
open OpeningRows (memoryRows)
open Memory.Bytecode.HostComposition (errors)
open private Integer.Bridge.SlotProofs.scheduled from
  BinaryJoltQed.Piop.Integer.Bridge.Proofs.SlotTransfer

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

variable {s : Shape}

set_option maxHeartbeats 800000 in
/-- The host checks use the reported terminal values. With no hosted members
the native terminal function is the only part needed across bundles. -/
private theorem same_host {A B : OracleBundle} {sh : NativeShape}
    (a : NativePart A sh) (b : NativePart B sh) (term : a.term = b.term)
    (claims : Fin (sh.claimCount + 0) → F128) (d : A.Data) (e : B.Data)
    (tr : OracleTranscript (hostProtocolSpec sh [])) :
    ∃ cs out, (hostProtocol a (shapes := []) noMembers claims).eval d tr = (cs, out, d) ∧
      (hostProtocol b (shapes := []) noMembers claims).eval e tr = (cs, out, e) := by
  let batch := Batching.combineClaimsProtocolSpec
    (Fin (sh.claimCount + ([] : List MemberShape).length) → F128)
  let rounds := hostRoundsProtocolSpec sh []
  let terminal := hostTerminalProtocolSpec sh []
  let rest := FreeM.append rounds fun _ => terminal
  rw [← Generic.Transcript.append_split batch (fun _ => rest) tr]
  generalize Generic.Transcript.split _ _ tr = parts
  rcases parts with ⟨⟨w, ⟨⟩⟩, restTr⟩
  rw [← Generic.Transcript.append_split rounds (fun _ => terminal) restTr]
  generalize Generic.Transcript.split _ _ restTr = parts
  rcases parts with ⟨body, values, outputs, ⟨⟩⟩
  obtain ⟨_, _, _, run⟩ := Integer.Bridge.SlotProofs.scheduled (w ⬝ᵥ claims) [] body
  obtain ⟨_, first⟩ := run A d (hostInitialStatement a (shapes := []) noMembers w).1
  obtain ⟨_, second⟩ := run B e (hostInitialStatement b (shapes := []) noMembers w).1
  have eqn : expectedFinalValue a (shapes := []) noMembers =
      expectedFinalValue b (shapes := []) noMembers := by
    funext weights point cols reports
    have : IsEmpty (Fin ([] : List MemberShape).length) := inferInstanceAs (IsEmpty (Fin 0))
    simp only [expectedFinalValue, Finset.sum_of_isEmpty (ι := Fin ([] : List MemberShape).length),
      term]
  unfold hostProtocol
  erw [Choreo.eval_bind, Choreo.eval_bind, Batching.eval_combineClaims, Batching.eval_combineClaims]
  dsimp only [CoreDefinitions.independentGenerator]
  erw [Choreo.eval_bind, Choreo.eval_bind, first, second]
  simp only [Choreo.eval, eqn]
  exact ⟨_, _, rfl, rfl⟩

variable (off : s.placement.integer = none) (i : Instance s) (aux : Auxiliary)

/-- Projection past the initial sheet message preserves the ordered checks
and the slot input on every outer transcript, including rejected ones. -/
theorem outer_eq (base : Native (ResumeCycles.oracles i) (placement i))
    (D : (Bundle s).Data) (tr : OracleTranscript (IndexedOuter.spec s)) :
    let out := (IndexedOuter.run off i).eval D tr
    let r := (NoM.outer base).eval D.2 (IndexedOuter.readerTranscript i tr)
    out.1 = r.1 ∧ out.2.2 = D ∧ r.2.2 = D.2 ∧
      OuterBind.forward i out.2.1 =
        slotInput (domain := ⟨(reader i).admitted.logT⟩) (shapes := []) r.2.1 := by
  intro out r
  let play := IndexedOuter.readerTranscript i tr
  let part := routedPart (bundle := Original.bundle i.frame) (logT := (reader i).admitted.logT)
    (outerWitness (oracles := ResumeCycles.oracles i) (placement i) base.program) play.1
  obtain ⟨cs, report, left, right⟩ := same_host (IndexedOuter.part i play.1) part rfl
    ![0] D D.2 play.2
  have eq : r = (cs, report, D.2) := right
  obtain ⟨checks, kept, input⟩ := OuterBind.handoff off i D tr
  rw [left] at checks input
  rw [eq]
  exact ⟨checks, kept, rfl, input⟩

/-- Public cycle rows followed by the memory rows with the joint receiver. -/
def rate : Errors (localTail i).spec :=
  price (cycleRows (checkedCycleEvents (AdmittedShape.replay i aux)) ++ memoryRows i aux)

def nodes : List Ledger.Epoch1.Node :=
  (cycleRows (checkedCycleEvents (AdmittedShape.replay i aux))).map Prod.snd ++
    TailBudget.memoryNodes i aux

open private CrossingRegistration.memoryMoves from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

private theorem same_memory (a b : Memory.Bytecode.NativeConfiguration (reader i).admitted)
    (cfg : a.configuration = b.configuration) :
    CrossingRegistration.memoryMoves (oracles := ResumeCycles.oracles i) a (placement i) =
      CrossingRegistration.memoryMoves (oracles := ResumeCycles.oracles i) b (placement i) := by
  cases a
  cases b
  cases cfg
  rfl

private theorem tail_spec (base : Native (ResumeCycles.oracles i) (placement i)) :
    (NoM.tail base).spec = (localTail i).spec := by
  unfold NoM.tail
  rw [same_memory i base.program (reader i).program (base.configuration.trans (reader i).config.symm)]
  rfl

section

/-- Only this comparison needs transport. On a resumed plan it reduces to the identity. -/
local instance {base : Native (ResumeCycles.oracles i) (placement i)} :
    CoeDep (Errors (NoM.tail base).spec) (NoM.tailPrice base (memoryRows i aux))
      (Errors (localTail i).spec) where
  coe := tail_spec i base ▸ NoM.tailPrice base (memoryRows i aux)

theorem rate_eq (base : Native (ResumeCycles.oracles i) (placement i)) :
    rate i aux = NoM.tailPrice base (memoryRows i aux) := by
  unfold rate
  rewrite [FitCycles.projection i aux base]
  exact (BinaryDraws.price_cast (tail_spec i base) _).symm

end

/-- Fit and pointwise prices use the actual cycle dimensions. The two memory
drops and the remainder after bytecode are already included. -/
theorem priced (route : Family → ℕ → ℕ) (xs : Selections i.frame)
    (w : Choreo.UniformChallenges (localTail i).spec) :
    Fits w (nodes i aux) ∧ atNode w (nodes i aux) = rate i aux ∧
    rate i aux = errors (p := (FitCycles.block i).spec) (q := (memoryTail i).spec)
      (price (cycleRows (checkedCycleEvents (AdmittedShape.replay i aux))))
      (MemoryCarry.cost (ResumeCycles.plan off i route xs)) := by
  have mem := TailBudget.memory_tail i aux off route xs (memoryTail i).uniform
  have draws := FitCycles.draws i aux off
  have cut := draws.price_append (memoryTail i).spec (memoryRows i aux)
  refine ⟨PathBudget.prepend_binary (p := (FitCycles.block i).spec) (q := (memoryTail i).spec)
    (memoryTail i).uniform w _ _ draws mem.1, ?_, ?_⟩
  · have start := PathBudget.atNode_prepend_binary (p := (FitCycles.block i).spec)
      (q := (memoryTail i).spec) (memoryTail i).uniform w draws (TailBudget.memoryNodes i aux)
    rw [mem.2.1] at start
    exact start.trans cut.symm
  · rw [TailBudget.memory_price i aux off route xs] at cut
    exact cut

variable (D : (Bundle s).Data) (tr : OracleTranscript (IndexedOuter.spec s))
    (h : History i.frame .store) (x : Point i.frame .store) (msg : Message .store)
    (sent : ValueFields F128) (ok : decode .store msg = some sent)

/-- The actual context of the exchange on the sheet-dependent comparison route. -/
def closing : Commitment.Closing (placement i) :=
  RunSlots.closing off i (RunSlots.routeAt i D.2)
    (OuterBind.forward i ((IndexedOuter.run off i).eval D tr).2.1)

abbrev reply :=
  Commitment.decodedReply (placement i) (reader i).program (closing off i D tr) h x msg sent ok

/-- The preceding load, when present, retains its own vector. Only the
closing store receives the first three coordinates of the five-vector. -/
theorem reply_eq (seed : Selections i.frame) :
    let route := RunSlots.routeAt i D.2
    let base := ResumeCycles.plan off i route seed
    reply off i D tr h x msg sent ok =
      NoM.decoded base route h D.2 (IndexedOuter.readerTranscript i tr) x msg sent ok := by
  intro route base
  have input := (outer_eq off i base D tr).2.2.2
  unfold reply closing
  rewrite [input]
  rfl

abbrev callback :=
  GroupedSlots.resume (placement i) (reader i).program (closing off i D tr)
    (.inr h.closes.1) (ResumeCycles.run off i (RunSlots.routeAt i D.2))

/-- Restore the load point, message and separate triple exactly when the
history contains that sample. The closing store wire is unchanged. -/
def exchangeTranscript (history : History i.frame .store) (store : OracleTranscript
    (Commitment.closingSpec i.frame .store (localTail i).spec)) :
    OracleTranscript (RunSlots.exchangeWire i) := by
  cases history with
  | storeOnly l r =>
    exact GroupedSlots.pull (GroupedSlots.wire_store i.frame (localTail i).spec l r).symm store
  | both l r prior =>
    let q := Commitment.closingSpec i.frame .store (localTail i).spec
    exact GroupedSlots.pull (GroupedSlots.wire_both i.frame (localTail i).spec l r).symm
      ⟨prior.point, prior.message, Commitment.branchTranscript (afterSpec q) prior.checked
        ⟨prior.coefficients, store⟩⟩

private theorem cancel {p q : OracleProtocolSpec} (e : p = q) (t : OracleTranscript q) :
    GroupedSlots.pull e (GroupedSlots.pull e.symm t) = t := by
  subst q
  rfl

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1000000 in
private theorem exchange_eval (store : OracleTranscript
    (Commitment.closingSpec i.frame .store (localTail i).spec)) :
    let input := OuterBind.forward i ((IndexedOuter.run off i).eval D tr).2.1
    let exchange := RunSlots.exchange off i (RunSlots.routeAt i D.2) input
    exchange.eval D.2 (exchangeTranscript i h store) =
      (Commitment.closingReply (placement i) (reader i).program (closing off i D tr) h
        (ResumeCycles.stop i) (callback off i D tr h)).eval D.2 store := by
  let p := placement i
  let n := (reader i).program
  let c := closing off i D tr
  have active := GroupedSlots.active_of_absent p c (congrArg Option.isSome off)
  let stop := ResumeCycles.stop i
  let k := ResumeCycles.run off i (RunSlots.routeAt i D.2)
  cases h with
  | storeOnly l r =>
    let e := GroupedSlots.wire_store i.frame (localTail i).spec l r
    have run := GroupedSlots.run_eval_store p n c active stop k l r D.2
      (GroupedSlots.pull e.symm store)
    erw [cancel e store] at run
    exact run
  | both l r prior =>
    let e := GroupedSlots.wire_both i.frame (localTail i).spec l r
    let q := Commitment.closingSpec i.frame .store (localTail i).spec
    let t : OracleTranscript (oneSpec i.frame .load q) :=
      ⟨prior.point, prior.message, Commitment.branchTranscript (afterSpec q) prior.checked
        ⟨prior.coefficients, store⟩⟩
    have run := GroupedSlots.run_eval_both p n c active stop k l r D.2 (GroupedSlots.pull e.symm t)
    erw [cancel e t] at run
    exact run.trans (GroupedSlots.first_accept p n c stop (callback off i D tr (.both l r prior))
      l r prior.point prior.message prior.sent prior.checked prior.coefficients D.2 store)

/-- Keep the enabled-empty guard and outer checks before the actual store
branch. This cut also applies to a rejected store message. -/
theorem run_eval (store : OracleTranscript
    (Commitment.closingSpec i.frame .store (localTail i).spec)) :
    let wire := Generic.Transcript.append (IndexedOuter.spec s) (fun _ => RunSlots.exchangeWire i)
      tr (exchangeTranscript i h store)
    let out := (IndexedOuter.run off i).eval D tr
    let close := Commitment.closingReply (placement i) (reader i).program (closing off i D tr) h
      (ResumeCycles.stop i) (callback off i D tr h)
    (RunSlots.run off i (RunSlots.routeAt i D.2)).eval D wire =
      RunSlots.prepend i out.1 (close.eval D.2 store) := by
  intro wire out close
  have run := RunSlots.run_eval off i (RunSlots.routeAt i D.2) D wire
  simp only [wire, Generic.Transcript.split_append] at run
  have kept := (OuterBind.handoff off i D tr).2.1
  rw [kept] at run
  exact run.trans (congrArg (RunSlots.prepend i out.1) (exchange_eval off i D tr h store))

private theorem pack_twice {A B C : Type} (ab : A = B) (bc : B = C) (v : A) :
    cast bc (cast ab v) = cast (ab.trans bc) v := by
  subst B C
  rfl

set_option maxHeartbeats 1000000 in
/-- The two dependent casts in the public callback carry the same entire
slot return as the occupied cast. In particular no pending field is rebuilt. -/
theorem resume_eq (xs : Selections i.frame) (v : Result (placement i)) :
    let route := RunSlots.routeAt i D.2
    let base := ResumeCycles.plan off i route xs
    callback off i D tr h xs v =
      NoM.continuation base (memoryRows i aux) (NoM.occupied h) route
        (Original.access i.frame (reader i).admitted) xs v := by
  intro route base
  have stmt : ResumeCycles.statement off i route xs
      (cast (GroupedSlots.result_eq (placement i) (reader i).program (closing off i D tr)
        (.inr h.closes.1) xs) v) = NoM.statement base (NoM.occupied h) v := by
    exact congrArg base.binding.statement (pack_twice
      (GroupedSlots.result_eq (placement i) (reader i).program (closing off i D tr)
        (.inr h.closes.1) xs) (ResumeCycles.result_eq off i route xs) v)
  let access := Original.access i.frame (reader i).admitted
  let rows := memoryRows i aux
  let prices := native_staged_prices base rows base rfl access
  exact congrArg (fun st : base.host.Statement =>
    (base.source.staged st (withoutInteger base.source base.absent access)).run
      (localTail i).spec (prices.2.1 st)) stmt

/-- The good branch needs separation only at the actual passing cycle
returns. Neither kind of malformed pointer requires these hypotheses. -/
def LiveInputs (xs : Selections i.frame) (v : Result (placement i)) : Prop :=
  let d := D.2
  let p := placement i
  let plan := ResumeCycles.plan off i (RunSlots.routeAt i d) xs
  BadCycle.Valid p d → (∀ address, BasePoint i.frame (p.bit d) address) →
    Protocol.ChunksOneHot (reader i).admitted.widths (Memory.Read.readFieldTable (plan.trace d)) ∧
    ∀ t : OracleTranscript plan.source.checkedSpec,
      let r := (plan.source.run (NoM.statement plan (NoM.occupied h) v)).eval d t
      (∀ chk ∈ r.1, chk.holds = true) → MemoryCarry.Separated plan r.2.1 d

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1200000 in
private theorem memory (z : Five) (v : Result (placement i)) :
    let d := D.2
    let route := RunSlots.routeAt i d
    let u := reply off i D tr h x msg sent ok
    let xs := u.selections (triple z)
    let base := ResumeCycles.plan off i route xs
    BadCycle.Valid (placement i) d → LiveInputs off i D h xs v →
      NoM.LiveSuffix base (memoryRows i aux) (NoM.occupied h) route
        (Original.access i.frame (reader i).admitted) xs v d x sent := by
  intro d route u xs base valid need
  let _ : Choreo.HasUniformChallenges (memoryTail i).spec := ⟨(memoryTail i).uniform⟩
  have paid : price (s := (memoryTail i).spec) (memoryRows i aux) = MemoryCarry.cost base :=
    TailBudget.memory_price i aux off route xs
  change NoM.AtLiveMemory base (NoM.occupied h) v d (StoreOpening (placement i) d x sent)
    (withoutInteger base.source base.absent (Original.access i.frame (reader i).admitted))
    (q := (memoryTail i).spec) (MemoryCarry.follows base) (price (memoryRows i aux))
  unfold NoM.AtLiveMemory
  intro stmt ports body r y passed _kept _linked _split _coverage _alpha _ram
  rw [paid]
  by_cases good : ∀ address, BasePoint i.frame ((placement i).bit d) address
  · obtain ⟨chunks, separate⟩ := need valid good
    have cert := MemoryCarry.checked_at_sheets off i xs h d (IndexedOuter.readerTranscript i tr)
      x msg sent ok (triple z) valid good chunks v body passed (separate body passed)
    exact cert (MemoryCarry.follows base y)
  · have cert := GuardBases.checked_bases base.source y base.absent d
    exact Router.Slots.Checked.weaken cert (fun all => (good all).elim) (fun _ _ yes => yes)

set_option maxHeartbeats 1000000 in
/-- Invalid cycle indicators use the original-sheet failure certificate at
the very same callback price, without a live read or slot truth premise. -/
theorem invalid (xs : Selections i.frame) (v : Result (placement i))
    (bad : ¬ BadCycle.Valid (placement i) D.2) :
    @Checked (Original.bundle i.frame) .empty Unit (localTail i).spec ⟨(localTail i).uniform⟩
      (callback off i D tr h xs v) D.2 False (fun _ _ => True) (rate i aux) := by
  let route := RunSlots.routeAt i D.2
  let base := ResumeCycles.plan off i route xs
  rw [resume_eq off i aux D tr h xs v, rate_eq i aux base]
  exact bad_cycle_staged_original base (NoM.statement base (NoM.occupied h) v) D.2 bad
    (memoryRows i aux) (OpeningRows.aligned i aux off route xs)

set_option maxHeartbeats 1200000 in
private theorem selected_checked (z : Five) (v : Result (placement i)) :
    let u := reply off i D tr h x msg sent ok
    let xs := u.selections (triple z)
    LiveInputs off i D h xs v →
      @Checked (Original.bundle i.frame) .empty Unit (localTail i).spec ⟨(localTail i).uniform⟩
        (callback off i D tr h xs v) D.2
        ((v, D.2) ∈ Router.Slots.Virtual.outputLanguage u.routing
          (u.gathers (u.sample (triple z))) (exitOf (placement i)) ∧
          StoreOpening (placement i) D.2 x sent)
        (fun _ _ => True) (rate i aux) := by
  intro u xs need
  let _ : Choreo.HasUniformChallenges (localTail i).spec := ⟨(localTail i).uniform⟩
  let route := RunSlots.routeAt i D.2
  let base := ResumeCycles.plan off i route xs
  by_cases valid : BadCycle.Valid (placement i) D.2
  · rw [resume_eq off i aux D tr h xs v, rate_eq i aux base]
    exact NoM.checked_live_cycles base (memoryRows i aux) (NoM.occupied h) route
      (Original.access i.frame (reader i).admitted) xs v D.2 x sent
      (memory off i aux D tr h x msg sent ok z v valid need)
  · exact Router.Slots.Checked.weaken (p := (localTail i).spec) (invalid off i aux D tr h xs v valid)
      False.elim (fun _ _ yes => yes)

private theorem at_return {B : OracleBundle} {V : Type} {e : VirtualOperands.ExitShape}
    (split : Script B B V (Router.Slots.Virtual.batchProtocolSpec e))
    (joint : Script B B (Five × V) (FinalGather.groupedSpec e))
    (d : B.Data) (z : Five) (t : OracleTranscript (Unread e))
    (fields count : V → Prop) (goal : V → B.Data → Prop)
    (facts : let run := split.eval d ⟨lanes z, t⟩
      joint.eval d ⟨z, t⟩ = (run.1, (z, run.2.1), run.2.2) ∧
      run.2.2 = d ∧ fields run.2.1 ∧ count run.2.1)
    (step : ∀ v, goal v d) :
    let run := split.eval d ⟨lanes z, t⟩
    joint.eval d ⟨z, t⟩ = (run.1, (z, run.2.1), run.2.2) ∧
    run.2.2 = d ∧ fields run.2.1 ∧ count run.2.1 ∧ goal run.2.1 run.2.2 := by
  intro run
  exact ⟨facts.1, facts.2.1, facts.2.2.1, facts.2.2.2,
    (congrArg (goal run.2.1) facts.2.1).mpr (step run.2.1)⟩

/-- The closing draw and the retained slot return have the same checks,
datum and coefficient count even if the slot evaluation rejects.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
theorem checked_resume (z : Five) (t : OracleTranscript (Unread (exitOf (placement i)))) :
    let u := reply off i D tr h x msg sent ok
    let last := u.sample (triple z)
    let xs := u.selections (triple z)
    let run := (u.slots last).eval D.2 ⟨lanes z, t⟩
    let v := run.2.1
    u.grouped.eval D.2 ⟨z, t⟩ = (run.1, (z, v), run.2.2) ∧
    run.2.2 = D.2 ∧ v.claims.laneCoefficients = lanes z ∧ v.count = (u.gathers last).length ∧
    (LiveInputs off i D h xs v →
      @Checked (Original.bundle i.frame) .empty Unit (localTail i).spec ⟨(localTail i).uniform⟩
        (callback off i D tr h xs v) run.2.2
        ((v, run.2.2) ∈ Router.Slots.Virtual.outputLanguage u.routing (u.gathers last)
          (exitOf (placement i)) ∧ StoreOpening (placement i) D.2 x sent)
        (fun _ _ => True) (rate i aux)) := by
  intro u last xs
  let d : (Original.bundle i.frame).Data := D.2
  let need : Result (placement i) → Prop := LiveInputs off i D h xs
  let opened := StoreOpening (placement i) D.2 x sent
  with_reducible
    refine at_return (B := Original.bundle i.frame) (V := Result (placement i))
      (e := exitOf (placement i)) (u.slots last) u.grouped d z t
      (fun v => v.claims.laneCoefficients = lanes z)
      (fun v => v.count = (u.gathers last).length)
      (fun v d => need v →
        @Checked (Original.bundle i.frame) .empty Unit (localTail i).spec ⟨(localTail i).uniform⟩
          (callback off i D tr h xs v) d
          ((v, d) ∈ Router.Slots.Virtual.outputLanguage u.routing (u.gathers last)
            (exitOf (placement i)) ∧ opened)
          (fun _ _ => True) (rate i aux)) (u.slot_eval d z t) ?_
  exact selected_checked off i aux D tr h x msg sent ok z

private theorem same_suffix {B : OracleBundle} {V : Type} {q : OracleProtocolSpec}
    (slot : List Choreo.VerifierCheck × V × B.Data) (data : B.Data)
    (next : V → Script B .empty Unit q) (rest : OracleTranscript q)
    (actual : V → B.Data → List Choreo.VerifierCheck × Unit × OracleBundle.empty.Data)
    (left right : List Choreo.VerifierCheck × Unit × OracleBundle.empty.Data)
    (kept : slot.2.2 = data) (eq : ∀ v, (next v).eval data rest = actual v data)
    (first : let out := (next slot.2.1).eval data rest
      left = (slot.1 ++ out.1, out.2))
    (second : let out := (next slot.2.1).eval data rest
      right = (slot.1 ++ out.1, out.2)) :
    let later := actual slot.2.1 slot.2.2
    left = (slot.1 ++ later.1, later.2) ∧ right = (slot.1 ++ later.1, later.2) := by
  rw [kept, ← eq]
  exact ⟨first, second⟩

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1200000 in
/-- Evaluation of the successful branch on the appended transcript. Both
the retained play and the closing message use the actual reader return.
Checks before the callback are preserved even on a failing suffix. -/
theorem closing_eval (z : Five) (t : OracleTranscript (Unread (exitOf (placement i))))
    (rest : OracleTranscript (localTail i).spec) :
    let u := reply off i D tr h x msg sent ok
    let next := callback off i D tr h
    let close := Commitment.closingReply (placement i) (reader i).program (closing off i D tr) h
      (ResumeCycles.stop i) next
    let wire := Generic.Transcript.append (Unread (exitOf (placement i)))
      (fun _ => (localTail i).spec) t rest
    let body := Commitment.branchTranscript
      (Commitment.closingChild (exitOf (placement i)) (localTail i).spec) ok ⟨z, wire⟩
    let slot := (u.slots (u.sample (triple z))).eval D.2 ⟨lanes z, t⟩
    let xs := u.selections (triple z)
    let route := RunSlots.routeAt i D.2
    let base := ResumeCycles.plan off i route xs
    let later := (NoM.continuation base (memoryRows i aux) (NoM.occupied h) route
      (Original.access i.frame (reader i).admitted) xs slot.2.1).eval slot.2.2 rest
    (close.eval D.2 ⟨x, msg, body⟩ = (slot.1 ++ later.1, later.2)) ∧
      (u.retained next).eval D.2 ⟨z, wire⟩ = (slot.1 ++ later.1, later.2) := by
  intro u next close wire body slot xs route base later
  let d : (Original.bundle i.frame).Data := D.2
  let actual := fun (v : Result (placement i)) (data : (Original.bundle i.frame).Data) =>
    (NoM.continuation base (memoryRows i aux) (NoM.occupied h) route
      (Original.access i.frame (reader i).admitted) xs v).eval data rest
  have eq : ∀ v, (next xs v).eval d rest = actual v d := fun v =>
    congrArg (fun script : Script (Original.bundle i.frame) .empty Unit (localTail i).spec =>
      script.eval d rest) (resume_eq off i aux D tr h xs v)
  have split := u.resume_eval (ResumeCycles.stop i) next d z t rest
  have start := GroupedSlots.closing_eval (placement i) (reader i).program (closing off i D tr)
    (ResumeCycles.stop i) h next x msg sent ok d z t rest
  with_reducible
    refine same_suffix (B := Original.bundle i.frame) (V := Result (placement i))
      (q := (localTail i).spec) slot d (next xs) rest actual _ _
      (u.slot_eval d z t).2.1 eq ?_ split.2
  with_reducible exact start.1

open private BudgetSlots.binary_lookup from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.BudgetSlots

include off in
/-- Add the grouped challenge and slot rows exactly once. A separate load
triple, when present, is already in the history before this cut. -/
theorem grouped_price (w : Choreo.UniformChallenges
    (together (exitOf (placement i)) (localTail i).spec))
    (route : Family → ℕ → ℕ) (xs : Selections i.frame)
    (history : History i.frame .store) :
    let ns := (FinalGather.rows .store).map Prod.snd ++ nodes i aux
    Fits w ns ∧ atNode w ns = errors (FinalGather.charges .store (exitOf (placement i)))
      (rate i aux) := by
  intro ns
  obtain ⟨_, _, _, _, _, _, _, draws, _⟩ := FinalGather.prices i aux rfl history
  have first : price (s := FinalGather.groupedSpec (exitOf (placement i)))
      (FinalGather.rows .store) = FinalGather.charges .store (exitOf (placement i)) :=
    funext (BudgetSlots.binary_lookup draws)
  have tail := priced off i aux route xs (localTail i).uniform
  refine ⟨PathBudget.prepend_binary (p := FinalGather.groupedSpec (exitOf (placement i)))
    (q := (localTail i).spec) (localTail i).uniform w _ _ draws tail.1, ?_⟩
  exact (PathBudget.atNode_prepend_binary (p := FinalGather.groupedSpec (exitOf (placement i)))
    (q := (localTail i).spec) (localTail i).uniform w draws (nodes i aux)).trans
    (congrArg₂ (errors (p := FinalGather.groupedSpec (exitOf (placement i)))
      (q := (localTail i).spec)) first tail.2.1)

open private CrossingRegistration.ActualGather.NoM.bind_draw from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.GatherApplication

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1600000 in
/-- Bind at the grouped return. The prior sum, all three discrepancies,
the independent increment opening and the sampled store equation are
protected together. The remaining hypotheses apply only under passing
slot checks, with separation needed only on passing cycles.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
theorem checked_grouped :
    let u := reply off i D tr h x msg sent ok
    let d := D.2
    let p := placement i
    let pre := h.earlier u.first (Placed.fixed p u.prog u.route)
    let truth := Straddle.trueFields (reader i).admitted.logT (shape i.frame .store)
      (Placed.witness p u.prog d .store) (records x) (theta x)
    let prior := (pre.map fun g => g.residual (reader i).admitted.logT d).sum
    letI : Choreo.HasUniformChallenges (localTail i).spec := ⟨(localTail i).uniform⟩
    (∀ (z : Five) (t : OracleTranscript (Unread (exitOf p))),
      let slot := (u.slots (u.sample (triple z))).eval d ⟨lanes z, t⟩
      (∀ chk ∈ slot.1, chk.holds = true) →
      LiveInputs off i D h (u.selections (triple z)) slot.2.1) →
    Checked (u.retained (callback off i D tr h)) d
      (((u.input, d) ∈ Router.Slots.inputLanguage u.routing ∧ prior = 0) ∧
        sent.discrepancy truth = 0 ∧ StoreOpening p d x sent ∧ storeResidual p u.prog d x = 0)
      (fun _ _ => True) (errors (FinalGather.charges .store (exitOf p)) (rate i aux)) := by
  intro u d p pre truth prior
  let _ : Choreo.HasUniformChallenges (localTail i).spec := ⟨(localTail i).uniform⟩
  -- Only routing is taken from this plan. Its two laws precede the closing draw.
  let src := (ResumeCycles.plan off i (RunSlots.routeAt i d) (u.selections 0)).source
  have first := checked_store_closing p d i aux rfl u (Native.placed_initial src)
    (Native.placed_terminal src) (fun _ _ => rfl) (Original.binary i.frame (reader i).admitted d)
  intro live
  let useLive := fun (z : Five) (v : Result p) => LiveInputs off i D h (u.selections (triple z)) v
  let data : (Original.bundle i.frame).Data := d
  unfold Decoded.retained
  let mid := fun (y : Five × Result p) (b : (Original.bundle i.frame).Data) =>
    (y.2, b) ∈ Router.Slots.Virtual.outputLanguage u.routing
      (u.gathers (u.sample (triple y.1))) (exitOf p) ∧ StoreOpening p data x sent
  with_reducible
    refine CrossingRegistration.ActualGather.NoM.bind_draw (B := Original.bundle i.frame) (V := Result p)
      (e := exitOf p) (q := (localTail i).spec)
      (fun z => u.slots (u.sample (triple z))) u.grouped
      (fun y => callback off i D tr h (u.selections (triple y.1)) y.2) data
      _ mid (FinalGather.charges .store (exitOf p)) (rate i aux)
      (fun z v => v.claims.laneCoefficients = lanes z ∧
        v.count = (u.gathers (u.sample (triple z))).length)
      useLive (u.slot_eval data) ?_ ?_ ?_
  · exact first
  · with_reducible exact fun z t passed _ => live z t passed
  exact selected_checked off i aux D tr h x msg sent ok

end BinaryJoltQed.Piop.Composition.Epoch1.ResumedStore
