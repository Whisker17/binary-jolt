import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PairedInteger
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

/-!
# The slot-to-opening comparison with reserved M

The M source count makes the slot prefix nonempty even with no live records.
One joined output per source, the column reads and the occupied crossings fix
the checked cycle wire. Both scripts use the same schedule before the coverage
response and the two crossing samples are known.

The evaluation comparison changes the crossing routes and transports the cycle
parts. It starts after registration, with one shared coverage response and pair
of selections.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction PFunctor Verifier Verifier.Transcript Router.Cycles
open Integer.Bridge Hosted
open Choreo (VerifierCheck)
open Straddle (Family)
open Spec.Epoch1 (PlacedHeader)
open private postMoves from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule
open private Aligned paired_step aligned_finish unprefix from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.PairedInteger
open private mProducts from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Statements.Join

variable {B : OracleBundle}

-- Eliminate only equalities of protocol specs. The results of the two slot
-- scripts need not have the same type, and each is its own cycle statement.
private theorem two_binds {X X' Y Y' : Type}
    {s s' t t' u plannedSlots plannedCycles : OracleProtocolSpec}
    (hs : s = plannedSlots) (hs' : s' = plannedSlots)
    (ht : t = plannedCycles) (ht' : t' = plannedCycles)
    (a : Script B B X s) (a' : Script B B X' s')
    (c : X → Script B B Y t) (c' : X' → Script B B Y' t')
    (sp : PhaseMap s) (sp' : PhaseMap s') (cp : PhaseMap t) (cp' : PhaseMap t')
    (k : Y → Batches B) (k' : Y' → Batches B) (d : B.Data)
    (agree : ∀ (ts : OracleTranscript s) (tc : OracleTranscript t),
      let q := a.eval d ts
      let q' := a'.eval d (cast (congrArg (fun w => OracleTranscript w) (hs.trans hs'.symm)) ts)
      let y := (c q.2.1).eval q.2.2 tc
      let z := (c' q'.2.1).eval q'.2.2
        (cast (congrArg (fun w => OracleTranscript w) (ht.trans ht'.symm)) tc)
      Aligned u (q.1 ++ y.1) (q'.1 ++ z.1) y.2.2 z.2.2 (k y.2.1) (k' z.2.1)) :
    Aligned (FreeM.append plannedSlots fun _ => FreeM.append plannedCycles fun _ => u)
      [] [] d d (.step a sp fun x => .step (c x) cp k)
        (.step a' sp' fun x => .step (c' x) cp' k') := by
  subst s s' t t'
  refine paired_step (spec := plannedSlots)
    (tail := FreeM.append plannedCycles fun _ => u) ?_
  intro ts q q'
  refine paired_step (spec := plannedCycles) (tail := u) ?_
  intro tc y z
  exact agree ts tc

namespace IntegerHost

open private noGroups from BinaryJoltQed.Piop.Composition.Proofs.Reduction.IntegerHost
open private integerMoves follows from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.IntegerSchedule

variable {b : BridgeView B} {p : Placement (committedTable b)}

private def reservedSlots (frame : PlacedHeader) : Moves :=
  Moves.batch (Router.Slots.Virtual.batchProtocolSpec (families frame).exitShape)

-- A generic CycleParts can contain additional native members. The concrete
-- integer builder has five. The reserved join itself always adds one.
private def joinedCore (logT : ℕ) (fs : Join.Families) (count outputs : ℕ) : Moves :=
  let load := fs.load.isSome
  let store := fs.store.isSome
  let native := NativeCells fs.advice load store fs.exit
  let ports := PortLinkCells (portFlagsOf fs.phase) (flavoursOf fs) (portClassesOf fs.phase)
    (incOwnedOf load fs.phase)
  (Moves.batch (Router.Cycles.configuredProtocolSpec logT fs.phase
    (count + 1 + (straddleFamilies load store).length)
    ((native × ports × (Fin outputs → F128)) × StraddleOpening load store))).followedBy .done

private def reservedCycles (bridge : BridgeView B) (frame : PlacedHeader) (count : ℕ) : Moves :=
  let fs := families frame
  let outputs := bridge.sourceCount + (Integer.Bridge.readPlan bridge).length + fs.crossingCount
  (joinedCore bridge.admitted.logT fs count outputs).followedBy
    ((postMoves fs).followedBy .done)

private def enclosingMoves (front : IntegerLayout p) (count : ℕ) : Moves :=
  (reservedSlots p.frame).followedBy ((reservedCycles b p.frame count).followedBy
    (integerMoves b.admitted p.frame front.reservation front.front.stage.plan.layout
      front.front.stage.levels.nonterminalCount))

private theorem key_spec {admitted : Admitted} {o : ConfiguredOracles admitted}
    (host : JoinHost admitted o) (keys : CycleKeys host)
    (joined : host.registered.joins = true) (noPorts : host.ports.count = 0) :
    host.runSpec (keyBatch host keys).toBatch =
      (joinedCore admitted.logT host.families host.native.batch.count
        host.registered.outputCount).spec := by
  unfold keyBatch
  rw [ite_eq_left joined]
  change (FreeM.append (Router.Cycles.configuredProtocolSpec admitted.logT host.phase
    (host.native.batch.count + (host.ports.count + 1) +
      (straddleFamilies host.load host.store).length)
    ((host.native.batch.Opening × host.ports.Opening × host.Values) ×
      StraddleOpening host.load host.store)) fun _ => OracleProtocolSpec.done) = _
  rw [noPorts, host.nativeWire, host.ports.wire]
  rfl

private theorem transported_count {admitted : Admitted} {o : ConfiguredOracles admitted}
    {frame : PlacedHeader} {gs hs : List (Router.Slots.Virtual.RoutedGather o.bundle)}
    (pieces : CycleParts o frame gs) (len : gs.length = hs.length) :
    (pieces.transport len).native.batch.count = pieces.native.batch.count := by
  cases gs <;> cases hs
  · rfl
  · simp at len
  · simp at len
  · rfl

private theorem registration_sizes (front : IntegerLayout p) (pointer : ℕ → ℕ)
    (src : Sources B) (cov : Coverage b) (xs : Selections p.frame) :
    let first := fromM front pointer cov
    let reg := register first src xs
    reg.gathers ≠ [] ∧ reg.joins = true ∧
      reg.outputCount = b.sourceCount + (Integer.Bridge.readPlan b).length +
        (families p.frame).crossingCount := by
  intro first reg
  let weights := gatherWeight b.registration b.live cov.membershipPoint cov.coefficients
  let provider := mProvider b weights cov.gatherValues pointer
  have size : provider.gathers.length = b.sourceCount := by
    simp only [provider, mProvider, mGathers, List.length_ofFn]
  have products : provider.products.length = b.sourceCount := by
    change ((mGathers b weights cov.gatherValues pointer).flatMap Join.traceProducts).length = _
    rw [mProducts, List.length_ofFn]
  refine ⟨?_, rfl, ?_⟩
  · intro empty
    have positive : 0 < b.sourceCount :=
      Nat.lt_of_le_of_lt (Nat.zero_le _) b.registration.adviceSource.isLt
    have earlier : first.provider.toList.flatMap Join.Provider.gathers = provider.gathers :=
      List.append_nil provider.gathers
    have len := congrArg List.length ((gather_order src first xs).symm.trans empty)
    rw [earlier, List.length_append, size, List.length_nil] at len
    exact (Nat.add_pos_left positive _).ne len.symm
  · rw [reg.outputCount_crossings, reg.crossings_length]
    change [provider.outputCount].sum + (families p.frame).crossingCount = _
    have reads : provider.readCount = (Integer.Bridge.readPlan b).length := rfl
    rw [List.sum_cons, List.sum_nil, Nat.add_zero, Join.Provider.outputCount, products, reads]

set_option maxHeartbeats 800000 in
private theorem prefix_specs (front : IntegerLayout p) (pointer : ℕ → ℕ)
    (src : Sources B) (cov : Coverage b) (xs : Selections p.frame)
    (pieces : CycleParts (cycleOracles b) p.frame (register (fromM front pointer cov) src xs).gathers) :
    let first := fromM front pointer cov
    let host := cycleHost (oracles := cycleOracles b) first src xs pieces
    ∀ source : CycleSource host p,
      Router.Slots.Virtual.configuredProtocolSpec host.exit host.registered.gathers =
        (reservedSlots p.frame).spec ∧
      source.checkedSpec = (reservedCycles b p.frame pieces.native.batch.count).spec := by
  intro first host source
  obtain ⟨present, joined, width⟩ := registration_sizes front pointer src cov xs
  constructor
  · change Router.Slots.Virtual.configuredProtocolSpec (families p.frame).exitShape
      (register first src xs).gathers = _
    cases eq : (register first src xs).gathers with
    | nil => exact (present eq).elim
    | cons => rfl
  · have yes : host.registered.joins = true := joined
    have count : host.registered.outputCount = b.sourceCount + (Integer.Bridge.readPlan b).length +
        host.families.crossingCount := width
    have noPorts : host.ports.count = 0 := by
      rw [host.ports.count_eq]
      exact congrArg₂ Nat.add (noGroups p.frame).1 (noGroups p.frame).2.1
    have core := key_spec host source.links yes noPorts
    rw [count] at core
    have post : host.afterBatchSpec = (postMoves host.families).spec := rfl
    exact congrArg₂ (fun batch after : OracleProtocolSpec =>
      FreeM.append batch fun _ => FreeM.append after fun _ => OracleProtocolSpec.done) core post

set_option maxHeartbeats 1000000 in
private theorem enclosing_follows (front : IntegerLayout p) (d : B.Data)
    (fit : BridgeShape p) (pointer : ℕ → ℕ) (certificate : PointerCertificateView b)
    (access : FrontAccess front) (src : Sources B) (cov : Coverage b) (xs : Selections p.frame)
    (pieces : CycleParts (cycleOracles b) p.frame (register (fromM front pointer cov) src xs).gathers) :
    (withM front pointer fit certificate access src cov xs pieces).Follows
      (enclosingMoves front pieces.native.batch.count).spec := by
  let first := fromM front pointer cov
  let host := cycleHost (oracles := cycleOracles b) first src xs pieces
  let m : MJoin b := ⟨host, cov, pointer, rfl, ⟨fit.load, fit.store⟩⟩
  let i : IntegerSource m p := ⟨pieces.contract, fit.configuration, rfl, layout first src xs⟩
  have specs := prefix_specs front pointer src cov xs pieces i.checked
  unfold enclosingMoves
  refine Batches.follows_step specs.1 fun _ => Batches.follows_step specs.2 fun y => ?_
  exact follows m i certificate front access y d

-- The projections in paired_integer are the identity bindings used by withM.
-- In particular the right statement is its own slot output on the cast wire.
set_option maxRecDepth 32768 in
set_option maxHeartbeats 2000000 in
private theorem paired_scripts (front : IntegerLayout p) (access : FrontAccess front)
    (fit : BridgeShape p) (pointer : ℕ → ℕ) (cov : Coverage b) (xs : Selections p.frame)
    (ρ σ : Family → ℕ → ℕ)
    (pieces : CycleParts (cycleOracles b) p.frame
      (register (fromM front pointer cov) (Placed.fixed p b.bytecode ρ) xs).gathers)
    (certificate : PointerCertificateView b) (d : B.Data) :
    let e := fromM front pointer cov
    let l := Placed.fixed p b.bytecode ρ
    let r := Placed.fixed p b.bytecode σ
    let moved := transportParts (oracles := cycleOracles b) p b.bytecode e xs ρ σ pieces
    let L := withM front pointer fit certificate access l cov xs pieces
    let R := withM front pointer fit certificate access r cov xs moved
    Aligned (enclosingMoves front pieces.native.batch.count).spec [] [] d d L R := by
  intro e l r moved L R
  let left := cycleHost (oracles := cycleOracles b) e l xs pieces
  let right := cycleHost (oracles := cycleOracles b) e r xs moved
  let m : MJoin b := ⟨left, cov, pointer, rfl, ⟨fit.load, fit.store⟩⟩
  let n : MJoin b := ⟨right, cov, pointer, rfl, ⟨fit.load, fit.store⟩⟩
  let i : IntegerSource m p := ⟨pieces.contract, fit.configuration, rfl, layout e l xs⟩
  let j : IntegerSource n p := ⟨moved.contract, fit.configuration, rfl, layout e r xs⟩
  let s := i.checked
  let t := j.checked
  let slots := Router.Slots.Virtual.configuredProtocol ⟨b.logT⟩ s.routing left.exit
    left.registered.gathers front.front.slots
  let slots' := Router.Slots.Virtual.configuredProtocol ⟨b.logT⟩ t.routing right.exit
    right.registered.gathers front.front.slots
  have a := prefix_specs front pointer l cov xs pieces s
  have a' := prefix_specs front pointer r cov xs moved t
  have count : moved.native.batch.count = pieces.native.batch.count :=
    transported_count pieces (register_observables p b.bytecode e xs ρ σ).2.2.2.1
  have rightSpec : t.checkedSpec = (reservedCycles b p.frame pieces.native.batch.count).spec :=
    a'.2.trans (congrArg (fun size => (reservedCycles b p.frame size).spec) count)
  obtain ⟨_, paired⟩ := paired_integer front access fit pointer cov xs ρ σ pieces
  refine two_binds (B := B) (u := (integerMoves b.admitted p.frame front.reservation
    front.front.stage.plan.layout front.front.stage.levels.nonterminalCount).spec)
    a.1 a'.1 a.2 rightSpec slots slots' s.run t.run
    (PhaseMap.hosted .routerSlots 2) (PhaseMap.hosted .routerSlots 2)
    s.checkedPhases t.checkedPhases (withInteger m i certificate front access)
    (withInteger n j certificate front access) d ?_
  intro ts tc q q' y z
  obtain ⟨_, cycles⟩ := paired d ts
  obtain ⟨fl, fr, equal⟩ := (cycles tc).2.2.2.2.2 certificate
  exact aligned_finish ⟨fl y.2.1, fr z.2.1, equal⟩

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1200000 in
/-- The five-member builder fits one schedule for every coverage response,
selection and route, including idle reservations. For general parts the native
member count fixes the corresponding schedule. The original parts and their
crossing-route transport give equal complete evaluations of
`withM`. The ordered checks determine the same first failure and decision.

The datum witnesses the sparse report dimensions and is the input to both
runs. The coverage response and checked crossing selections are shared inputs.
This does not identify a separately constructed right builder.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`,
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
theorem enclosing_integer (front : IntegerLayout p) (d : B.Data) :
    let slots := (reservedSlots p.frame).spec
    let cycles := fun n => (reservedCycles b p.frame n).spec
    let tail := (integerMoves b.admitted p.frame front.reservation front.front.stage.plan.layout
      front.front.stage.levels.nonterminalCount).spec
    let later := fun n => FreeM.append (cycles n) fun _ => tail
    let wire := fun n => FreeM.append slots fun _ => later n
    (∀ (fit : BridgeShape p) (pointer : ℕ → ℕ) (certificate : PointerCertificateView b)
        (access : FrontAccess front) (ρ : Family → ℕ → ℕ) (cov : Coverage b) (xs : Selections p.frame),
      (withM front pointer fit certificate access (Placed.fixed p b.bytecode ρ) cov xs
        (parts front pointer ρ cov xs)).Follows (wire 5)) ∧
    ∀ (fit : BridgeShape p) (pointer : ℕ → ℕ) (certificate : PointerCertificateView b)
      (access : FrontAccess front) (cov : Coverage b) (xs : Selections p.frame)
      (ρ σ : Family → ℕ → ℕ)
      (pieces : CycleParts (cycleOracles b) p.frame
        (register (fromM front pointer cov) (Placed.fixed p b.bytecode ρ) xs).gathers),
      let e := fromM front pointer cov
      let l := Placed.fixed p b.bytecode ρ
      let r := Placed.fixed p b.bytecode σ
      let moved := transportParts (oracles := cycleOracles b) p b.bytecode e xs ρ σ pieces
      let L := withM front pointer fit certificate access l cov xs pieces
      let R := withM front pointer fit certificate access r cov xs moved
      let n := pieces.native.batch.count
      moved.native.batch.count = n ∧
      ∃ (fl : L.Follows (wire n)) (fr : R.Follows (wire n)),
        let left := L.run (wire n) fl
        let right := R.run (wire n) fr
        (∀ tr : OracleTranscript (wire n), left.eval d tr = right.eval d tr) ∧
        ∀ (ts : OracleTranscript slots) (tc : OracleTranscript (cycles n)) (tt : OracleTranscript tail),
          let tr := Generic.Transcript.append slots (fun _ => later n) ts
            (Generic.Transcript.append (cycles n) (fun _ => tail) tc tt)
          let x := left.eval d tr
          let y := right.eval d tr
          x = y ∧ x.1 = y.1 ∧
            (x.1.takeWhile VerifierCheck.holds).length =
              (y.1.takeWhile VerifierCheck.holds).length ∧
            (x.1.dropWhile VerifierCheck.holds).head? =
              (y.1.dropWhile VerifierCheck.holds).head? ∧
            x.1.all VerifierCheck.holds = y.1.all VerifierCheck.holds := by
  intro slots cycles tail later wire
  constructor
  · intro fit pointer certificate access ρ cov xs
    exact enclosing_follows front d fit pointer certificate access (Placed.fixed p b.bytecode ρ)
      cov xs (parts front pointer ρ cov xs)
  intro fit pointer certificate access cov xs ρ σ pieces e l r moved L R n
  have count : moved.native.batch.count = n :=
    transported_count pieces (register_observables p b.bytecode e xs ρ σ).2.2.2.1
  have fl : L.Follows (wire n) := enclosing_follows front d fit pointer certificate access
    l cov xs pieces
  have fr : R.Follows (wire n) := by
    rw [← count]
    exact enclosing_follows front d fit pointer certificate access r cov xs moved
  refine ⟨count, fl, fr, ?_⟩
  intro left right
  have agree := paired_scripts front access fit pointer cov xs ρ σ pieces certificate d
  have same : ∀ tr : OracleTranscript (wire n), left.eval d tr = right.eval d tr := by
    intro tr
    exact (unprefix (prior := []) (prior' := []) rfl (agree fl fr tr)).1
  refine ⟨same, ?_⟩
  intro ts tc tt tr x y
  have eq : x = y := same tr
  have checks : x.1 = y.1 := congrArg Prod.fst eq
  refine ⟨eq, checks, ?_⟩
  rw [checks]
  exact ⟨rfl, rfl, rfl⟩

end IntegerHost

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
