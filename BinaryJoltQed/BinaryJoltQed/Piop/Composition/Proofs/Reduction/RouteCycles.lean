import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RegistrationPair
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RunSlots

/-!
# Crossing routes from the configured slot return through the original opening

Fix the two selections. Transport one cycle builder, then identify the installed
components with those of the second native plan. The configured slot checks can
therefore be cancelled from the paired evaluations, leaving the two actual
resumptions on the same unread transcript. No check has to pass.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction PFunctor Verifier Verifier.Transcript
open Integer.Bridge
open Router.Cycles (ConfiguredOracles)
open Router.Slots.Virtual (RoutedGather ConfiguredOutput configuredProtocol configuredProtocolSpec)
open Spec.Epoch1 (Shape Instance)
open Commitment (reader)
open Straddle (Family)
open private same_registration slots_eq source_eq from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.RegisteredCharges
open private build_one from BinaryJoltQed.Piop.Composition.Proofs.Reduction.OuterRegistration
open private PairedRuns on_wire from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.RegistrationPair
open private GroupedSlots.child_cases from BinaryJoltQed.Piop.Composition.Proofs.Reduction.Exchange
open private run_applyBatch from BinaryJoltQed.Piop.Composition.Proofs.Carry

namespace RouteCycles

section Hosts

variable {a : Admitted} {o : ConfiguredOracles a}

private def Components (h g : JoinHost a o) : Prop :=
  HEq h.native g.native ∧ HEq h.ports g.ports ∧ HEq h.straddles g.straddles

private theorem host_ext (h g : JoinHost a o) (familiesEq : h.families = g.families)
    (statementEq : h.Statement = g.Statement) (fields : Components h g)
    (registration : HEq h.registered g.registered) (slots : HEq h.slots g.slots)
    (counts : HEq h.productCountTables g.productCountTables) : h = g := by
  cases h with
  | mk f X n p k r u _ _ c =>
    cases g with
    | mk f' X' n' p' k' r' u' _ _ c' =>
      change f = f' at familiesEq
      change X = X' at statementEq
      subst f' X'
      obtain ⟨native, ports, links⟩ := fields
      have hn : n = n' := eq_of_heq native
      have hp : p = p' := eq_of_heq ports
      have hk : k = k' := eq_of_heq links
      have hr : r = r' := eq_of_heq registration
      subst n' p' k' r'
      have hu : u = u' := eq_of_heq slots
      have hc : c = c' := eq_of_heq counts
      subst u' c'
      rfl

private theorem same_id {X Y : Type} (eq : X = Y) : HEq (@id X) (@id Y) := by
  subst Y
  rfl

end Hosts

open ResumeCycles (oracles placement first sources plan gathers localTail memoryTail)

variable {s : Shape} (off : s.placement.integer = none) (i : Instance s)
    (ρ σ : Family → ℕ → ℕ) (xs : Selections i.frame)

-- After splitting on the two reservations, both statements reduce to the same
-- native or prefix type. The tables in Native.keys read the placed rows directly.
set_option maxRecDepth 32768 in
set_option maxHeartbeats 2000000 in
private theorem native_components :
    Components (plan off i ρ xs).host (plan off i σ xs).host := by
  rcases xs with ⟨⟨load, hl⟩, ⟨store, hs⟩⟩
  cases load <;> cases store <;> exact ⟨HEq.rfl, HEq.rfl, HEq.rfl⟩

private abbrev Parts (route : Family → ℕ → ℕ) (xs : Selections i.frame) :=
  CycleParts (oracles i) i.frame (gathers off i route xs)

private abbrev installed (route : Family → ℕ → ℕ) (xs : Selections i.frame)
    (parts : Parts off i route xs) :=
  cycleHost (oracles := oracles i) (first off i) (sources i route) xs parts

private abbrev moveParts (parts : Parts off i ρ xs) :=
  transportParts (oracles := oracles i) (placement i) (reader i).program (first off i) xs ρ σ parts

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1200000 in
private theorem moved_host (parts : Parts off i ρ xs)
    (realizes : installed off i ρ xs parts = (plan off i ρ xs).host) :
    installed off i σ xs (moveParts off i ρ σ xs parts) = (plan off i σ xs).host := by
  let moved := moveParts off i ρ σ xs parts
  let right := plan off i σ xs
  obtain ⟨_, native, ports, links, _, _⟩ :=
    transported_slots (oracles := oracles i) (placement i) (reader i).program (first off i)
      xs ρ σ parts (reader i).config
  have kept : Components (installed off i ρ xs parts) (installed off i σ xs moved) :=
    ⟨native, ports, links⟩
  rw [realizes] at kept
  obtain ⟨n, p, k⟩ := native_components off i ρ σ xs
  have fields : Components (installed off i σ xs moved) right.host :=
    ⟨kept.1.symm.trans n, kept.2.1.symm.trans p, kept.2.2.symm.trans k⟩
  have reg := same_registration right.registered (register (first off i) (sources i σ) xs)
    right.families rfl rfl rfl rfl rfl rfl
  exact host_ext (installed off i σ xs moved) right.host right.families.symm
    (ResumeCycles.result_eq off i σ xs) fields reg.symm
    (same_id (ResumeCycles.result_eq off i σ xs)) HEq.rfl

section Configured

private theorem reindex {B : OracleBundle} {domain : Router.Slots.TraceDomain}
    {e e' : VirtualOperands.ExitShape} {gs gs' : List (RoutedGather B)}
    (routing : Router.Slots.NativeRouting domain B) (input : Router.Slots.Input domain)
    (exit : e' = e) (entries : gs' = gs)
    (out : ConfiguredOutput domain e gs = ConfiguredOutput domain e' gs')
    (k : ConfiguredOutput domain e' gs' → Batches B) :
    Batches.step (configuredProtocol domain routing e' gs' input)
      (PhaseMap.hosted .routerSlots 2) k =
    Batches.step (configuredProtocol domain routing e gs input)
      (PhaseMap.hosted .routerSlots 2) (fun x => k (cast out x)) := by
  subst e' gs'
  rfl

/-- The configured slot call used in the decoded branch of the grouped exchange. -/
abbrev slots (route : Family → ℕ → ℕ) (xs : Selections i.frame) (input : RunSlots.Input i) :=
  GroupedSlots.slots (placement i) (reader i).program (RunSlots.closing off i route input) xs

private abbrev selected (route : Family → ℕ → ℕ) (xs : Selections i.frame)
    (input : RunSlots.Input i) :=
  Batches.step (slots off i route xs input) (PhaseMap.hosted .routerSlots 2)
    (ResumeCycles.batches off i route xs)

private abbrev built (route : Family → ℕ → ℕ) (xs : Selections i.frame)
    (parts : Parts off i route xs) :=
  withoutM (oracles := oracles i) (placement i) (congrArg Option.isSome off)
    (reader i).program (reader i).config (Original.access i.frame (reader i).admitted)
    (sources i route) xs parts

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1000000 in
private theorem built_eq (parts : Parts off i ρ xs)
    (realizes : installed off i ρ xs parts = (plan off i ρ xs).host) :
    built off i ρ xs parts = selected off i ρ xs := by
  funext input
  let p := plan off i ρ xs
  let access := Original.access i.frame (reader i).admitted
  let src : CycleSource (installed off i ρ xs parts) (placement i) :=
    ⟨parts.contract, (reader i).program, (reader i).config, rfl,
      layout (first off i) (sources i ρ) xs⟩
  refine (slots_eq p realizes src (binding (first off i) (sources i ρ) xs parts)
    rfl access input).trans ?_
  exact reindex (ResumeCycles.routing i) input (ResumeCycles.exit_eq off i ρ xs)
    (ResumeCycles.gathers_eq off i ρ xs) (ResumeCycles.result_eq off i ρ xs)
    (fun x => p.source.noIntegerScript p.absent access (p.binding.statement x))

private theorem cycle_wire {h : JoinHost (reader i).admitted (oracles i)}
    (src : CycleSource h (placement i)) (realizes : h = (plan off i ρ xs).host)
    (program : src.native = (reader i).program) :
    FreeM.append src.checkedSpec (fun _ => (memoryTail i).spec) = (localTail i).spec := by
  subst h
  rw [source_eq src (plan off i ρ xs).source program]
  exact (ResumeCycles.schedule off i ρ xs).symm

private theorem reindex_pair {B : OracleBundle} {I : Type} {spec t u : OracleProtocolSpec}
    {L R L' R' : I → Batches B} (tail : t = u) (left : L = L') (right : R = R')
    (pair : PairedRuns (FreeM.append spec fun _ => t) L R) :
    PairedRuns (FreeM.append spec fun _ => u) L' R' := by
  subst u L' R'
  exact pair

/- The first route fixes the builder. Both paired scripts then use the reader's
own native plan, original column access and selection-indexed resumption. -/
set_option maxRecDepth 32768 in
set_option maxHeartbeats 2000000 in
private theorem paired :
    PairedRuns (FreeM.append (configuredProtocolSpec (families i.frame).exitShape
      (gathers off i ρ xs)) fun _ => (localTail i).spec)
      (selected off i ρ xs) (selected off i σ xs) := by
  let p := plan off i ρ xs
  obtain ⟨parts, realizes, _⟩ := build_one (oracles := oracles i) (placement i)
    (reader i).program (reader i).config p.scope p.absent (sources i ρ) xs
  let src : CycleSource (installed off i ρ xs parts) (placement i) :=
    ⟨parts.contract, (reader i).program, (reader i).config, rfl,
      layout (first off i) (sources i ρ) xs⟩
  have other := moved_host off i ρ σ xs parts realizes
  exact reindex_pair (spec := configuredProtocolSpec (families i.frame).exitShape
      (gathers off i ρ xs)) (cycle_wire off i ρ xs src realizes rfl)
    (built_eq off i ρ xs parts realizes)
    (built_eq off i σ xs (moveParts off i ρ σ xs parts) other)
    (transported_withoutM (o := oracles i) (placement i) (reader i).program p.absent xs ρ σ
      parts (reader i).config (Original.access i.frame (reader i).admitted)).2.2

end Configured

open GroupedSlots (pull)

private theorem bind_on {B : OracleBundle} {X : Type} {u tail w : OracleProtocolSpec}
    (head : Script B B X u) (phases : PhaseMap u) (k : X → Batches B)
    (runs : ∀ x, (k x).Follows tail) (eq : w = FreeM.append u (fun _ => tail))
    (h : (Batches.step head phases k).Follows w) (d : B.Data) (tr : OracleTranscript w) :
    ((Batches.step head phases k).run w h).eval d tr =
      (head.bind fun x => (k x).run tail (runs x)).eval d (pull eq tr) := by
  subst w
  have bind : (Batches.step head phases k).run _ h =
      head.bind (fun z => (k z).run tail (runs z)) :=
    run_applyBatch (fun _ : Unit => head) id phases (fun _ : Unit => k)
      (fun _ => runs) (fun _ => h) () tr
  rewrite [bind]
  rfl

section Cancellation

variable {B : OracleBundle} {X Y I : Type} {u v tail : OracleProtocolSpec}

private theorem split_at (head : Script B B X u) (phases : PhaseMap u)
    (rest : X → Batches B) (runs : ∀ x, (rest x).Follows tail)
    (h : (Batches.step head phases rest).Follows (FreeM.append u fun _ => tail))
    (d : B.Data) (t : OracleTranscript u) (tr : OracleTranscript tail) :
    let x := head.eval d t
    let last := ((rest x.2.1).run tail (runs x.2.1)).eval x.2.2 tr
    ((Batches.step head phases rest).run _ h).eval d
      (Generic.Transcript.append u (fun _ => tail) t tr) = (x.1 ++ last.1, last.2) := by
  intro x last
  have step := bind_on head phases rest runs rfl h d
    (Generic.Transcript.append u (fun _ => tail) t tr)
  exact step.trans (Choreo.eval_bind head (fun z => (rest z).run tail (runs z)) d t tr)

private theorem cancel_checks {a b : List Choreo.VerifierCheck} {x y : RunSlots.Outcome}
    (first : a = b) (full : (a ++ x.1, x.2) = (b ++ y.1, y.2)) : x = y := by
  subst b
  have ordered : a ++ x.1 = a ++ y.1 := congrArg Prod.fst full
  have returned := congrArg Prod.snd full
  exact Prod.ext (List.append_inj ordered rfl).2 returned

-- Eliminate the schedule equality while the two result types are still independent.
private theorem cancel_slots (eq : u = v)
    (left : I → Script B B X u) (right : I → Script B B Y v)
    (pl : PhaseMap u) (pr : PhaseMap v) (l : X → Batches B) (r : Y → Batches B)
    (fl : ∀ x, (l x).Follows tail) (fr : ∀ y, (r y).Follows tail)
    (pair : PairedRuns (FreeM.append u fun _ => tail)
      (fun input => Batches.step (left input) pl l)
      (fun input => Batches.step (right input) pr r))
    (input : I) (d : B.Data) (t : OracleTranscript u) :
    let x := (left input).eval d t
    let y := (right input).eval d (cast (congrArg (fun w => OracleTranscript w) eq) t)
    x.1 = y.1 → ∀ tr : OracleTranscript tail,
      ((l x.2.1).run tail (fl x.2.1)).eval x.2.2 tr =
        ((r y.2.1).run tail (fr y.2.1)).eval y.2.2 tr := by
  subst v
  intro x y same tr
  obtain ⟨hl, hr, agree⟩ := pair
  have full := agree input d (Generic.Transcript.append u (fun _ => tail) t tr)
  exact cancel_checks same ((split_at (left input) pl l fl (hl input) d t tr).symm.trans
    (full.trans (split_at (right input) pr r fr (hr input) d t tr)))

end Cancellation

abbrev slotSpec (route : Family → ℕ → ℕ) (xs : Selections i.frame) :=
  configuredProtocolSpec (families i.frame).exitShape (gathers off i route xs)

/-- The two casts depend on the same selections. Each continuation consumes its
own full output and returned sheets, and the remaining transcript is unchanged. -/
def Agreement : Prop :=
  ∃ (spec : slotSpec off i ρ xs = slotSpec off i σ xs)
    (out : ResumeCycles.Result off i ρ xs = ResumeCycles.Result off i σ xs),
    ∀ (input : RunSlots.Input i) (d : i.frame.Sheets) (t : OracleTranscript (slotSpec off i ρ xs)),
      let x := (slots off i ρ xs input).eval d t
      let y := (slots off i σ xs input).eval d
        (cast (congrArg (fun w => OracleTranscript w) spec) t)
      x.1 = y.1 ∧ cast out x.2.1 = y.2.1 ∧ x.2.2 = y.2.2 ∧
        SlotProjections (reader i).admitted i.frame
          (register (first off i) (sources i ρ) xs) (register (first off i) (sources i σ) xs)
          x.2.1 y.2.1 ∧
        ∀ tr : OracleTranscript (localTail i).spec,
          (ResumeCycles.run off i ρ xs x.2.1).eval x.2.2 tr =
            (ResumeCycles.run off i σ xs y.2.1).eval y.2.2 tr

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1200000 in
private theorem extend_slots
    (transport : SlotTransport (reader i).admitted i.frame
      (register (first off i) (sources i ρ) xs) (register (first off i) (sources i σ) xs)
      (ResumeCycles.routing i) (ResumeCycles.routing i)) :
    Agreement off i ρ σ xs := by
  obtain ⟨spec, out, compare⟩ := transport
  refine ⟨spec, out, ?_⟩
  intro input d t x y
  obtain ⟨checks, returned, data, views⟩ := compare input d t
  refine ⟨checks, returned, data, views, ?_⟩
  exact cancel_slots (B := Original.bundle i.frame) (I := RunSlots.Input i)
    (X := ResumeCycles.Result off i ρ xs) (Y := ResumeCycles.Result off i σ xs)
    (tail := (localTail i).spec) spec (slots off i ρ xs) (slots off i σ xs)
    (PhaseMap.hosted .routerSlots 2) (PhaseMap.hosted .routerSlots 2)
    (ResumeCycles.batches off i ρ xs) (ResumeCycles.batches off i σ xs)
    (ResumeCycles.follows off i ρ xs) (ResumeCycles.follows off i σ xs)
    (paired off i ρ σ xs) input d t checks

/-- For each fixed pair of selections, the verifier preserves the slot result
up to its index cast and every subsequent check through the original opening.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`,
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
theorem transport : Agreement off i ρ σ xs :=
  extend_slots off i ρ σ xs (register_slot_eval (placement i) (reader i).program
    (first off i) xs ρ σ (ResumeCycles.routing i))

/-- At the specified datum the second route also agrees with the live row
pointers. The evaluation comparison itself holds for every input datum. -/
theorem at_sheets (d : i.frame.Sheets) :
    CrossingWeight.Route (plan off i (RunSlots.routeAt i d) xs).source d ∧
      Agreement off i ρ (RunSlots.routeAt i d) xs :=
  ⟨RunSlots.routeAt_agrees off i xs d,
    extend_slots off i ρ (RunSlots.routeAt i d) xs (RunSlots.slot_transport off i ρ xs d)⟩

section Exchange

open Router.Slots.Virtual (batchProtocol batchProtocolSpec VirtualOutput)
open Commitment (closingReply closingSpec bothReplies)

variable (input : RunSlots.Input i) (d : i.frame.Sheets)

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1000000 in
private theorem bound_pair {w : OracleProtocolSpec}
    (l : w = FreeM.append (slotSpec off i ρ xs) (fun _ => (localTail i).spec))
    (r : w = FreeM.append (slotSpec off i σ xs) (fun _ => (localTail i).spec))
    (tr : OracleTranscript w) :
    ((slots off i ρ xs input).bind (ResumeCycles.run off i ρ xs)).eval d (pull l tr) =
    ((slots off i σ xs input).bind (ResumeCycles.run off i σ xs)).eval d (pull r tr) := by
  obtain ⟨hl, hr, eq⟩ := on_wire (selected off i ρ xs) (selected off i σ xs)
    l.symm (paired off i ρ σ xs)
  have left := bind_on (slots off i ρ xs input) (PhaseMap.hosted .routerSlots 2)
    (ResumeCycles.batches off i ρ xs) (ResumeCycles.follows off i ρ xs) l (hl input) d tr
  have right := bind_on (slots off i σ xs input) (PhaseMap.hosted .routerSlots 2)
    (ResumeCycles.batches off i σ xs) (ResumeCycles.follows off i σ xs) r (hr input) d tr
  exact left.symm.trans ((eq input d tr).trans right)

-- On the prefix branch reindex the entire bind. This keeps the dependent cast
-- at the callback and leaves the common lane and mix challenges in place.
private theorem prefix_form {B : OracleBundle} {domain : Router.Slots.TraceDomain}
    {tail : OracleProtocolSpec} (routing : Router.Slots.NativeRouting domain B)
    (exit : VirtualOperands.ExitShape) (gs : List (RoutedGather B)) (present : gs ≠ [])
    (out : VirtualOutput domain exit = ConfiguredOutput domain exit gs)
    (k : ConfiguredOutput domain exit gs → Script B .empty Unit tail)
    (x : Router.Slots.Input domain) (data : B.Data) :
    ∃ eq : (FreeM.append (batchProtocolSpec exit) fun _ => tail) =
        FreeM.append (configuredProtocolSpec exit gs) (fun _ => tail),
      ∀ tr : OracleTranscript (FreeM.append (batchProtocolSpec exit) fun _ => tail),
        ((batchProtocol domain routing gs exit x).bind (fun y => k (cast out y))).eval data tr =
        ((configuredProtocol domain routing exit gs x).bind k).eval data (pull eq tr) := by
  cases gs with
  | nil => exact (present rfl).elim
  | cons => exact ⟨rfl, fun _ => rfl⟩

private abbrev next (route : Family → ℕ → ℕ) (input : RunSlots.Input i)
    (occ : i.frame.ranks .load ≠ 0 ∨ i.frame.ranks .store ≠ 0) :=
  GroupedSlots.resume (placement i) (reader i).program (RunSlots.closing off i route input)
    occ (ResumeCycles.run off i route)

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1000000 in
private theorem prefix_pair (occ : i.frame.ranks .load ≠ 0 ∨ i.frame.ranks .store ≠ 0)
    (tr : OracleTranscript (FreeM.append (batchProtocolSpec (families i.frame).exitShape)
      fun _ => (localTail i).spec)) :
    let batch := fun route => batchProtocol ⟨(reader i).admitted.logT⟩ (ResumeCycles.routing i)
      (gathers off i route xs) (families i.frame).exitShape input
    ((batch ρ).bind (next off i ρ input occ xs)).eval d tr =
      ((batch σ).bind (next off i σ input occ xs)).eval d tr := by
  intro batch
  have form (route : Family → ℕ → ℕ) :=
    prefix_form (ResumeCycles.routing i) (families i.frame).exitShape (gathers off i route xs)
      (GroupedSlots.nonempty (placement i) (reader i).program
        (RunSlots.closing off i route input) occ xs)
      (GroupedSlots.result_eq (placement i) (reader i).program
        (RunSlots.closing off i route input) occ xs)
      (ResumeCycles.run off i route xs) input d
  obtain ⟨l, left⟩ := form ρ
  obtain ⟨r, right⟩ := form σ
  exact (left tr).trans ((bound_pair off i ρ σ xs input d l r tr).trans (right tr).symm)

set_option maxRecDepth 32768 in
set_option maxHeartbeats 1600000 in
private theorem closing_pair {f : Family} (history : FinalGather.History i.frame f)
    (occ : i.frame.ranks .load ≠ 0 ∨ i.frame.ranks .store ≠ 0)
    (tr : OracleTranscript (closingSpec i.frame f (localTail i).spec)) :
    let close := fun route => closingReply (placement i) (reader i).program
      (RunSlots.closing off i route input) history (ResumeCycles.stop i)
      (next off i route input occ)
    (close ρ).eval d tr = (close σ).eval d tr := by
  intro close
  obtain ⟨x, m, t⟩ := tr
  rcases GroupedSlots.child_cases (Commitment.closingChild (families i.frame).exitShape
    (localTail i).spec) (decode f m) t with ⟨bad, u, rfl⟩ | ⟨sent, good, u, rfl⟩
  · cases u
    have reject (route : Family → ℕ → ℕ) :=
      (Commitment.closingReply_reject (placement i) (reader i).program
        (RunSlots.closing off i route input) history (ResumeCycles.stop i)
        (next off i route input occ) x m bad d).1
    exact (reject ρ).trans (reject σ).symm
  · obtain ⟨z, tail⟩ := u
    have decoded (route : Family → ℕ → ℕ) :=
      let reply := Commitment.decodedReply (placement i) (reader i).program
        (RunSlots.closing off i route input) history x m sent good
      let start := accept (ResumeCycles.stop i)
        (fun last => (reply.slots last).bind (next off i route input occ (history.extend last)))
        x m sent good (ActualGather.triple z) d ⟨ActualGather.lanes z, tail⟩
      (Commitment.closingReply_eval (placement i) (reader i).program
        (RunSlots.closing off i route input) history (ResumeCycles.stop i)
        (next off i route input occ) x m sent good d ⟨z, tail⟩).trans start
    let chosen := history.extend ⟨x, m, sent, good, ActualGather.triple z⟩
    exact (decoded ρ).trans ((prefix_pair off i ρ σ chosen input d occ
      ⟨ActualGather.lanes z, tail⟩).trans (decoded σ).symm)

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1000000 in
private theorem both_pair (l : i.frame.ranks .load ≠ 0) (r : i.frame.ranks .store ≠ 0)
    (tr : OracleTranscript (oneSpec i.frame .load
      (closingSpec i.frame .store (localTail i).spec))) :
    let both := fun route => bothReplies (placement i) (reader i).program
      (RunSlots.closing off i route input) (ResumeCycles.stop i)
      (next off i route input (.inl l)) l r
    (both ρ).eval d tr = (both σ).eval d tr := by
  intro both
  obtain ⟨x, m, t⟩ := tr
  rcases GroupedSlots.child_cases (afterSpec (closingSpec i.frame .store (localTail i).spec))
      (decode .load m) t with ⟨bad, u, rfl⟩ | ⟨sent, good, u, rfl⟩
  · cases u
    have reject (route : Family → ℕ → ℕ) :=
      GroupedSlots.first_reject (placement i) (reader i).program
        (RunSlots.closing off i route input) (ResumeCycles.stop i)
        (next off i route input (.inl l)) l r x m bad d
    exact (reject ρ).trans (reject σ).symm
  · obtain ⟨coeff, rest⟩ := u
    have acceptLoad (route : Family → ℕ → ℕ) :=
      GroupedSlots.first_accept (placement i) (reader i).program
        (RunSlots.closing off i route input) (ResumeCycles.stop i)
        (next off i route input (.inl l)) l r x m sent good coeff d rest
    exact (acceptLoad ρ).trans ((closing_pair off i ρ σ input d
      (.both l r ⟨x, m, sent, good, coeff⟩) (.inl l) rest).trans (acceptLoad σ).symm)

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1200000 in
/-- The same grouped transcript selects the same history on both routes, or
stops at the same bad vector. This includes a store after a decoded load.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
theorem exchange_eq (tr : OracleTranscript (RunSlots.exchangeWire i)) :
    (RunSlots.exchange off i ρ input).eval d tr = (RunSlots.exchange off i σ input).eval d tr := by
  let p := placement i
  let n := (reader i).program
  let c := fun route => RunSlots.closing off i route input
  have active (route : Family → ℕ → ℕ) :=
    GroupedSlots.active_of_absent p (c route) (congrArg Option.isSome off)
  let stop := ResumeCycles.stop i
  let k := fun route => ResumeCycles.run off i route
  by_cases l : i.frame.ranks .load = 0
  · by_cases r : i.frame.ranks .store = 0
    · have bare (route : Family → ℕ → ℕ) :=
        GroupedSlots.run_eval_neither p n (c route) (active route) stop (k route) l r d tr
      exact (bare ρ).trans ((bound_pair off i ρ σ (GroupedSlots.absentSelections i.frame l r)
        input d (GroupedSlots.wire_configured (q := (localTail i).spec) p n (c ρ) (active ρ) l r)
        (GroupedSlots.wire_configured (q := (localTail i).spec) p n (c σ) (active σ) l r) tr).trans
          (bare σ).symm)
    · have store (route : Family → ℕ → ℕ) :=
        GroupedSlots.run_eval_store p n (c route) (active route) stop (k route) l r d tr
      exact (store ρ).trans ((closing_pair off i ρ σ input d (.storeOnly l r) (.inr r)
        (GroupedSlots.pull (GroupedSlots.wire_store i.frame (localTail i).spec l r) tr)).trans
          (store σ).symm)
  · by_cases r : i.frame.ranks .store = 0
    · have load (route : Family → ℕ → ℕ) :=
        GroupedSlots.run_eval_load p n (c route) (active route) stop (k route) l r d tr
      exact (load ρ).trans ((closing_pair off i ρ σ input d (.loadOnly l r) (.inl l)
        (GroupedSlots.pull (GroupedSlots.wire_load i.frame (localTail i).spec l r) tr)).trans
          (load σ).symm)
    · have both (route : Family → ℕ → ℕ) :=
        GroupedSlots.run_eval_both p n (c route) (active route) stop (k route) l r d tr
      exact (both ρ).trans ((both_pair off i ρ σ input d l r
        (GroupedSlots.pull (GroupedSlots.wire_both i.frame (localTail i).spec l r) tr)).trans
          (both σ).symm)

end Exchange

/-- Specialize the comparison to the placed cycles of this datum. The fixed
route still drives the verifier. Only the specialized route gets live agreement.
This compares evaluations, without equating honest prover strategies. -/
theorem exchange_at (input : RunSlots.Input i) (d : i.frame.Sheets)
    (tr : OracleTranscript (RunSlots.exchangeWire i)) :
    (RunSlots.exchange off i ρ input).eval d tr =
        (RunSlots.exchange off i (RunSlots.routeAt i d) input).eval d tr ∧
      ∀ selected : Selections i.frame,
        CrossingWeight.Route (plan off i (RunSlots.routeAt i d) selected).source d :=
  ⟨exchange_eq off i ρ (RunSlots.routeAt i d) input d tr,
    fun selected => RunSlots.routeAt_agrees off i selected d⟩

set_option maxRecDepth 16384 in
set_option maxHeartbeats 800000 in
/-- The outer checks are the same prefix on both sides. The child sees the
forwarded input and projection of the returned commitment on this transcript. -/
theorem run_eq (d : (Commitment.Bundle s).Data) (tr : OracleTranscript (RunSlots.localWire i)) :
    (RunSlots.run off i ρ).eval d tr = (RunSlots.run off i σ).eval d tr := by
  let parts := Generic.Transcript.split (IndexedOuter.spec s) (fun _ => RunSlots.exchangeWire i) tr
  let out := (IndexedOuter.run off i).eval d parts.1
  have child := exchange_eq off i ρ σ (OuterBind.forward i out.2.1)
    ((Commitment.original s).f out.2.2) parts.2
  exact (RunSlots.run_eval off i ρ d tr).trans
    ((congrArg (RunSlots.prepend i out.1) child).trans (RunSlots.run_eval off i σ d tr).symm)

/-- At the supplied commitment, specialize the crossing pointers for analysis
without changing the evaluation of the fixed-route script. -/
theorem run_at (d : (Commitment.Bundle s).Data) (tr : OracleTranscript (RunSlots.localWire i)) :
    (RunSlots.run off i ρ).eval d tr =
        (RunSlots.run off i (RunSlots.routeAt i d.2)).eval d tr ∧
      ∀ selected : Selections i.frame,
        CrossingWeight.Route (plan off i (RunSlots.routeAt i d.2) selected).source d.2 :=
  ⟨run_eq off i ρ (RunSlots.routeAt i d.2) d tr,
    fun selected => RunSlots.routeAt_agrees off i selected d.2⟩

end RouteCycles

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
