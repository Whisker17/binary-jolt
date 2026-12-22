import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CrossingRegistrationPlaced
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CycleCharges
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Front

/-!
# Cycle charges for the sampled registration without M

The outer batch supplies the slot input and the oracles. Each successfully
checked reservation contributes its trace gather followed by its RAM gather,
loads before stores. The same registration supplies the cycle host.

This accounts for complete typed transcripts after successful registration.
A rejected value message stops before its coefficients, and an earlier wire or
slot failure can prevent execution from reaching the cycle checks. The ledger
sum assigns charges only to the cycle fragment.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Integer.Bridge Hosted Router.Cycles Ledger Ledger.Epoch1
open Router.Slots.Virtual (ConfiguredOutput)
open Reduce.Cycles (TableView)
open Spec.Epoch1 (PlacedHeader)
open Choreo (VerifierCheck)

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {view : TableView admitted oracles.bundle}

private theorem zip_pairs {α β : Type} (xs : List α) (f g : α → β) :
    (((xs.map f).zip (xs.map g)).flatMap fun pair => [pair.1, pair.2]) =
      xs.flatMap fun x => [f x, g x] := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    exact congrArg (fun rest => f x :: g x :: rest) ih

private theorem scalar_traces {bundle : OracleBundle} (logT : ℕ)
    (lo st : Option (Join.CrossingGather bundle)) :
    (Join.crossingScalar (logT := logT) lo st).toList.flatMap Join.Provider.gathers =
      (lo.toList ++ st.toList).map Join.CrossingGather.gather := by
  cases lo <;> cases st
  · rfl
  all_goals
    simp only [Join.crossingScalar, Option.toList_some, List.flatMap_cons, List.flatMap_nil,
      List.append_nil, Join.crossingProvider]

private theorem paired {bundle : OracleBundle} (logT : ℕ)
    (lo st : Option (Join.CrossingGather bundle))
    (hl : ∀ c ∈ lo, c.family = .load) (hs : ∀ c ∈ st, c.family = .store) :
    (Join.Registered.crossingOnly (logT := logT) lo st hl hs).gathers =
      (lo.toList ++ st.toList).flatMap fun c => [c.gather, c.ram] := by
  change (((Join.crossingScalar (logT := logT) lo st).toList.flatMap Join.Provider.gathers).zip
    ((lo.toList ++ st.toList).map Join.CrossingGather.ram)).flatMap (fun pair => [pair.1, pair.2]) = _
  rw [scalar_traces]
  exact zip_pairs _ Join.CrossingGather.gather Join.CrossingGather.ram

/-- The family index carries the shape proofs. All six data fields are
independent of the presentation of that index. -/
private theorem same_registration {bundle : OracleBundle} {logT : ℕ} {a b : Join.Families}
    (x : Join.Registered bundle logT a) (y : Join.Registered bundle logT b)
    (index : a = b) (integer : x.integer = y.integer) (products : x.products = y.products)
    (bigint : x.bigint = y.bigint) (hash : x.hash = y.hash)
    (load : x.load = y.load) (store : x.store = y.store) : HEq x y := by
  subst b
  cases x
  cases y
  dsimp only at integer products bigint hash load store
  cases integer
  cases products
  cases bigint
  cases hash
  cases load
  cases store
  rfl

/-- Transport the native wire and its output contract together with the slot
statement. The host constructed by registration then has exactly these parts. -/
private theorem realize {frame : PlacedHeader}
    (first : Earlier frame oracles.bundle admitted.logT)
    (src : Sources oracles.bundle) (samples : Selections frame)
    {fs : Join.Families} (r : Join.Registered oracles.bundle admitted.logT fs)
    (index : fs = families frame) (same : HEq r (register first src samples))
    (empty : r.products.length = 0)
    (n : NativeConfiguration admitted oracles
      (ConfiguredOutput ⟨admitted.logT⟩ fs.exitShape r.gathers) fs.phase)
    (ports : PortLinks admitted oracles.bundle
      (LinkedStatement (ConfiguredOutput ⟨admitted.logT⟩ fs.exitShape r.gathers) fs.phase)
      (portFlagsOf fs.phase) (portClassesOf fs.phase) (flavoursOf fs)
      (incOwnedOf fs.load.isSome fs.phase))
    (links : StraddleLinks admitted oracles.bundle
      (LinkedStatement (ConfiguredOutput ⟨admitted.logT⟩ fs.exitShape r.gathers) fs.phase)
      fs.load.isSome fs.store.isSome)
    (wire : n.batch.Opening = NativeCells fs.advice fs.load.isSome fs.store.isSome fs.exit)
    (contract :
      ({ n with
         view := fun out =>
           Join.cycleInput admitted (Join.slotOutput (exit := fs.exitShape) r.gathers out) } :
        NativeConfiguration admitted oracles
          (ConfiguredOutput ⟨admitted.logT⟩ fs.exitShape r.gathers) fs.phase).OutputContract) :
    ∃ parts : CycleParts oracles frame (register first src samples).gathers,
      cycleHost first src samples parts =
        ({ families := fs
           Statement := ConfiguredOutput ⟨admitted.logT⟩ fs.exitShape r.gathers
           native :=
             { n with
               view := fun out =>
                 Join.cycleInput admitted (Join.slotOutput (exit := fs.exitShape) r.gathers out) }
           ports := ports
           straddles := links
           registered := r
           slots := id
           sharedInput := fun _ => rfl
           nativeWire := wire
           productCountTables := fun i => Fin.elim0 (Fin.cast empty i) } :
          JoinHost admitted oracles) := by
  subst fs
  have eq : r = register first src samples := eq_of_heq same
  subst r
  exact ⟨⟨n, contract, wire, ports, links⟩, rfl⟩

private theorem source_eq {placed : Placement view} {host : JoinHost admitted oracles}
    (x y : CycleSource host placed) (same : x.native = y.native) : x = y := by
  cases x
  cases y
  dsimp only at same
  cases same
  rfl

private theorem binding_eq {host : JoinHost admitted oracles}
    (x y : SlotBinding host) (same : x.statement = y.statement) : x = y := by
  cases x
  cases y
  dsimp only at same
  cases same
  rfl

private theorem slots_eq {placed : Placement view} (p : Native oracles placed)
    {host : JoinHost admitted oracles} (same : host = p.host)
    (source : CycleSource host placed) (slots : SlotBinding host)
    (program : source.native = p.program) (access : Openings.ColumnAccess view)
    (i : Router.Slots.Input ⟨admitted.logT⟩) :
    source.withSlots slots i (source.noIntegerScript p.absent access) =
      p.source.withSlots p.binding i (p.source.noIntegerScript p.absent access) := by
  subst host
  have b : slots = p.binding := binding_eq slots p.binding (funext fun out => slots.keeps out)
  rw [source_eq source p.source program, b]

/-- Split a complete slot, cycle and suffix transcript at both batch boundaries.
The continuation receives each computed result and its updated oracle data. -/
private theorem two_steps {bundle : OracleBundle} {X Y : Type}
    {s t u : OracleProtocolSpec}
    (slots : Script bundle bundle X s) (cycles : X → Script bundle bundle Y t)
    (sp : PhaseMap s) (cp : PhaseMap t) (rest : Y → Batches bundle)
    (runs : ∀ y, (rest y).Follows u) (data : bundle.Data)
    (ts : OracleTranscript s) (tc : OracleTranscript t) (tu : OracleTranscript u) :
    let later := FreeM.append t fun _ => u
    let schedule := FreeM.append s fun _ => later
    let tr := Generic.Transcript.append s (fun _ => later) ts
      (Generic.Transcript.append t (fun _ => u) tc tu)
    let start := Batches.step slots sp fun x => Batches.step (cycles x) cp rest
    let q := slots.eval data ts
    let y := (cycles q.2.1).eval q.2.2 tc
    ∃ h : start.Follows schedule,
      (((start.run schedule h).eval data tr).1.all VerifierCheck.holds = true ↔
        q.1.all VerifierCheck.holds = true ∧ y.1.all VerifierCheck.holds = true ∧
          (((rest y.2.1).run u (runs y.2.1)).eval y.2.2 tu).1.all VerifierCheck.holds = true) := by
  intro later schedule tr start q y
  let next := fun x => Batches.step (cycles x) cp rest
  have follows : ∀ x, (next x).Follows later := fun _ => ⟨u, rfl, runs⟩
  refine ⟨⟨later, rfl, follows⟩, ?_⟩
  have first := step_checks (tail := later) slots sp next follows data tr
  have second := step_checks (tail := u) (cycles q.2.1) cp rest runs q.2.2
    (Generic.Transcript.append t (fun _ => u) tc tu)
  simp only [tr, Generic.Transcript.split_append] at first
  simp only [Generic.Transcript.split_append] at second
  exact first.trans (and_congr_right fun _ => second)

set_option maxHeartbeats 800000 in
private theorem staged {placed : Placement view} (p : Native oracles placed)
    (i : Router.Slots.Input ⟨admitted.logT⟩) (data : oracles.bundle.Data)
    (ts : OracleTranscript (Router.Slots.Virtual.configuredProtocolSpec p.host.exit
      p.registered.gathers)) (tc : OracleTranscript p.source.checkedSpec)
    (access : Openings.ColumnAccess view) (tail : OracleProtocolSpec)
    (runs : ∀ y, (withoutInteger p.source p.absent access y).Follows tail)
    (tt : OracleTranscript tail) :
    let slots := Router.Slots.Virtual.configuredProtocol ⟨admitted.logT⟩ p.source.routing
      p.host.exit p.registered.gathers i
    let q := slots.eval data ts
    let y := (p.source.run (p.binding.statement q.2.1)).eval q.2.2 tc
    let s := Router.Slots.Virtual.configuredProtocolSpec p.host.exit p.registered.gathers
    let later := FreeM.append p.source.checkedSpec fun _ => tail
    let schedule := FreeM.append s fun _ => later
    let tr := Generic.Transcript.append s (fun _ => later) ts
      (Generic.Transcript.append p.source.checkedSpec (fun _ => tail) tc tt)
    let start := p.source.withSlots p.binding i (p.source.noIntegerScript p.absent access)
    ∃ h : start.Follows schedule,
      (((start.run schedule h).eval data tr).1.all VerifierCheck.holds = true ↔
        q.1.all VerifierCheck.holds = true ∧ y.1.all VerifierCheck.holds = true ∧
          (((withoutInteger p.source p.absent access y.2.1).run tail
            (runs y.2.1)).eval y.2.2 tt).1.all VerifierCheck.holds = true) := by
  intro slots q y s later schedule tr start
  exact two_steps (s := s) (t := p.source.checkedSpec) (u := tail) slots
    (fun out => p.source.run (p.binding.statement out))
    (PhaseMap.hosted .routerSlots 2)
    (PhaseMap.append (p.host.runSpec (keyBatch p.host p.source.links).toBatch)
      (FreeM.append p.host.afterBatchSpec fun _ => OracleProtocolSpec.done)
      (PhaseMap.hosted .routerCycles (1 + p.host.phase.isSome.toNat))
      (PhaseMap.append p.host.afterBatchSpec OracleProtocolSpec.done p.source.postPhases
        (fun node => node.val.elim)))
    (withoutInteger p.source p.absent access) runs data ts tc tt

set_option maxHeartbeats 1600000 in
/-- For every successful selection, construct the native no-M host from the
sampled point, response and coefficients. Evaluate its slots on the actual
outer result. The cycle terminal determines the assigned prefix, independently
of whether the earlier checks passed. With a common suffix schedule, acceptance
of the registered script requires all three stages on their own outputs.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem registered_charges (placed : Placement view)
    (program : Memory.Bytecode.NativeConfiguration admitted)
    (configuration : program.configuration = placed.frame.registration.configuration)
    (scope : program.configuration.InScope = true)
    (noInteger : placed.frame.placement.integer.isSome = false)
    (pointer : Straddle.Family → ℕ → ℕ) (samples : Selections placed.frame)
    (data : oracles.bundle.Data)
    (toOuter : OracleTranscript (OracleProtocolSpec.challenge (Fin (6 + admitted.logT) → F128)
      (hostProtocolSpec (outerShape admitted.logT) []))) :
    let src := Placed.fixed placed program pointer
    let first := noM (oracles := oracles) placed noInteger
    let reg := register first src samples
    let p : Native oracles placed :=
      { program := program
        configuration := configuration
        scope := scope
        absent := noInteger
        load := samples.load.entry src
        store := samples.store.entry src
        loadKind := samples.load.kind src
        storeKind := samples.store.kind src
        layout := layout first src samples }
    let outer : Script oracles.bundle oracles.bundle (HostOutput (outerShape admitted.logT) [])
        (OracleProtocolSpec.challenge (Fin (6 + admitted.logT) → F128)
          (hostProtocolSpec (outerShape admitted.logT) [])) :=
      Choreo.challenge (Fin (6 + admitted.logT) → F128) fun tau =>
        hostProtocol (routedPart (bundle := oracles.bundle) (outerWitness placed program) tau)
          (shapes := []) noMembers ![0]
    let output := outer.evalClaim data toOuter
    let i := slotInput (domain := ⟨admitted.logT⟩) (shapes := []) output.1
    HEq p.registered reg ∧ p.host.exit = (families placed.frame).exitShape ∧
    p.registered.gathers = reg.gathers ∧
    reg.gathers = ((samples.load.entry src).toList ++ (samples.store.entry src).toList).flatMap
      (fun c => [c.gather, c.ram]) ∧
    ∃ parts : CycleParts oracles placed.frame reg.gathers,
      cycleHost first src samples parts = p.host ∧
      (∀ access, withoutM placed noInteger program configuration access src samples parts i =
        p.source.withSlots p.binding i (p.source.noIntegerScript noInteger access)) ∧
      ∀ (ts : OracleTranscript (Router.Slots.Virtual.configuredProtocolSpec p.host.exit reg.gathers))
        (tc : OracleTranscript p.source.checkedSpec),
      let sh := p.cycleProjection
      let slots := Router.Slots.Virtual.configuredProtocol ⟨admitted.logT⟩ p.source.routing
        p.host.exit reg.gathers i
      let q := slots.eval output.2 ts
      let y := (p.source.run (p.binding.statement q.2.1)).eval q.2.2 tc
      let k := (y.1.takeWhile VerifierCheck.holds).length
      let ok := y.1.all VerifierCheck.holds
      let batch := (Generic.Transcript.split (p.host.runSpec p.source.checkedBatch)
        (fun _ => FreeM.append p.host.afterBatchSpec fun _ => OracleProtocolSpec.done) tc).1
      let nodes := challengeNodesOn oracleRoles p.source.checkedSpec (Generic.Transcript.path tc)
      let stop := if k = 0 then 0 else if k = admitted.logT + 3 then
          (challengeNodesOn oracleRoles (p.host.runSpec p.source.checkedBatch) batch.path).card
        else nodes.card
      let paid := (if ok then checkedCycleEvents sh else cycleBatchEvents sh).flatMap Event.nodes
      q.2.2 = output.2 ∧ reg.splits (domain := ⟨admitted.logT⟩) (exit := p.host.exit) q.2.1 = true ∧
      k = (if ok then admitted.logT + 5 else admitted.logT + 3) ∧
      y.1[admitted.logT + 3]? = some ⟨"router cycles", ok⟩ ∧
      (sh.cycleEvents.flatMap Event.nodes).take stop = paid ∧
      (∑ c ∈ nodes.filter (fun c => before c < stop ∧ p.source.checkedPhases c ≠ none),
        (((cycleRows (checkedCycleEvents sh))[before c]?).map
          fun row => row.2.price.error).getD 0) =
        (paid.map fun node => node.price.error).sum ∧
      (paid.map fun node => node.price.error).sum ≤
        (((checkedCycleEvents sh).flatMap Event.nodes).map fun node => node.price.error).sum ∧
      ∀ (access : Openings.ColumnAccess view) (tail : OracleProtocolSpec)
        (runs : ∀ result, (withoutInteger p.source noInteger access result).Follows tail)
        (tt : OracleTranscript tail),
      let s := Router.Slots.Virtual.configuredProtocolSpec p.host.exit reg.gathers
      let later := FreeM.append p.source.checkedSpec fun _ => tail
      let schedule := FreeM.append s fun _ => later
      let tr := Generic.Transcript.append s (fun _ => later) ts
        (Generic.Transcript.append p.source.checkedSpec (fun _ => tail) tc tt)
      let start := withoutM placed noInteger program configuration access src samples parts i
      ∃ h : start.Follows schedule,
        (((start.run schedule h).eval output.2 tr).1.all VerifierCheck.holds = true ↔
          q.1.all VerifierCheck.holds = true ∧ ok = true ∧
            (((withoutInteger p.source noInteger access y.2.1).run tail
              (runs y.2.1)).eval y.2.2 tt).1.all VerifierCheck.holds = true) := by
  intro src first reg p outer output i
  have same : HEq p.registered reg :=
    same_registration p.registered reg p.families rfl rfl rfl rfl rfl rfl
  have gathers : p.registered.gathers = reg.gathers :=
    (Placed.noM_slots (oracles := oracles) placed noInteger src samples).2
  have built : ∃ parts : CycleParts oracles placed.frame reg.gathers,
      cycleHost first src samples parts = p.host :=
    realize (oracles := oracles) first src samples p.registered p.families same rfl
      p.host.native p.host.ports p.host.straddles p.host.nativeWire p.source.contract
  obtain ⟨parts, hostEq⟩ := built
  have script (access : Openings.ColumnAccess view) :
      withoutM placed noInteger program configuration access src samples parts i =
        p.source.withSlots p.binding i (p.source.noIntegerScript noInteger access) := by
    let source : CycleSource (cycleHost first src samples parts) placed :=
      ⟨parts.contract, program, configuration, rfl, layout first src samples⟩
    exact slots_eq p hostEq source (binding first src samples parts) rfl access i
  refine ⟨same, congrArg Join.Families.exitShape p.families, gathers,
    gathers.symm.trans (paired admitted.logT p.load p.store p.loadKind p.storeKind),
    parts, hostEq, script, ?_⟩
  intro ts tc sh slots q y k ok batch nodes stop paid
  obtain ⟨kept, splitOK, position, site, prefixEq, price, bound⟩ :=
    p.cycle_charges i output.2 ts tc
  refine ⟨kept, splitOK, position, site, prefixEq, price, bound, ?_⟩
  intro access tail runs tt s later schedule tr
  rw [script access]
  exact staged p i output.2 ts tc access tail runs tt

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
