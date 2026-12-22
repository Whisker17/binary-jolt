import BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

/-!
# The first failing check from the outer batch through the checked cycles

One typed transcript fixes the outer result and registration response. On a
successful response the unread transcript splits at the selected slots and
cycles. Its suffix runs on their returned statements and data. The evaluator
retains later checks even after a failure, so the length of the passing prefix
of the entire list determines the assigned cycle charges.

Only cycle nodes are priced here. The result does not identify byte consumption
or prove a local soundness bound for the surrounding stages.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Integer.Bridge Hosted Router.Cycles Ledger Ledger.Epoch1
open Reduce.Cycles (TableView)
open Choreo (VerifierCheck)
open private run_applyBatch from BinaryJoltQed.Piop.Composition.Proofs.Carry
open private CycleSource.batch_rejection from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.BatchRejection
open private readBoth from BinaryJoltQed.Piop.Composition.Proofs.Reduction.OuterRegistration
open private memoryMoves memory_follows_all from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

/- The supplied moves produce an output at every step. This avoids any
inhabitation assumption on the intermediate output types. -/
private theorem same_schedule {bundle : OracleBundle} (b : Batches bundle) :
    ∀ {s t : OracleProtocolSpec}, b.Follows s → b.Follows t →
      bundle.Data → OracleTranscript s → s = t := by
  induction b with
  | finish =>
    intro s t hs ht _ _
    exact (show s = OracleProtocolSpec.done from hs).trans
      (show t = OracleProtocolSpec.done from ht).symm
  | @step input output X spec batch phases rest ih =>
    intro s t hs ht data tr
    obtain ⟨u, rfl, ru⟩ := hs
    obtain ⟨v, rfl, rv⟩ := ht
    let parts := Generic.Transcript.split spec (fun _ => u) tr
    let q := (batch.eval data parts.1).2
    exact congrArg (fun last : OracleProtocolSpec => FreeM.append spec fun _ => last)
      (ih q.1 (ru q.1) (rv q.1) q.2 parts.2)

private theorem step_list {bundle : OracleBundle} {X : Type} {s t : OracleProtocolSpec}
    (batch : Script bundle bundle X s) (phases : PhaseMap s)
    (rest : X → Batches bundle) (runs : ∀ x, (rest x).Follows t)
    (data : bundle.Data) (tr : OracleTranscript (FreeM.append s fun _ => t)) :
    let parts := Generic.Transcript.split s (fun _ => t) tr
    let q := batch.eval data parts.1
    let joined := (Batches.step batch phases rest).run (FreeM.append s fun _ => t)
      ⟨t, rfl, runs⟩
    (joined.eval data tr).1 =
      q.1 ++ (((rest q.2.1).run t (runs q.2.1)).eval q.2.2 parts.2).1 := by
  intro parts q joined
  have bind : joined = batch.bind (fun x => (rest x).run t (runs x)) :=
    run_applyBatch (fun _ : Unit => batch) id phases (fun _ : Unit => rest)
      (fun _ => runs) (fun _ => ⟨t, rfl, runs⟩) () tr
  rw [bind]
  conv_lhs => rw [← Generic.Transcript.append_split s (fun _ => t) tr]
  rw [Choreo.eval_bind]

private theorem two_lists {bundle : OracleBundle} {X Y : Type}
    {s t u tail : OracleProtocolSpec}
    (slots : Script bundle bundle X s) (cycles : X → Script bundle bundle Y t)
    (sp : PhaseMap s) (cp : PhaseMap t) (rest : Y → Batches bundle)
    (runs : ∀ y, (rest y).Follows u) (data : bundle.Data) (tr : OracleTranscript tail)
    (h : (Batches.step slots sp fun x => Batches.step (cycles x) cp rest).Follows tail) :
    let start := Batches.step slots sp fun x => Batches.step (cycles x) cp rest
    let later := FreeM.append t fun _ => u
    ∃ eq : tail = FreeM.append s (fun _ => later),
      let a := Generic.Transcript.split s (fun _ => later) (eq ▸ tr)
      let b := Generic.Transcript.split t (fun _ => u) a.2
      let q := slots.eval data a.1
      let y := (cycles q.2.1).eval q.2.2 b.1
      ((start.run tail h).eval data tr).1 =
        q.1 ++ (y.1 ++ (((rest y.2.1).run u (runs y.2.1)).eval y.2.2 b.2).1) := by
  intro start later
  let next := fun x => Batches.step (cycles x) cp rest
  have follows : ∀ x, (next x).Follows later := fun _ => ⟨u, rfl, runs⟩
  have eq : tail = FreeM.append s (fun _ => later) :=
    same_schedule start h ⟨later, rfl, follows⟩ data tr
  subst tail
  refine ⟨rfl, ?_⟩
  intro a b q y
  exact (step_list slots sp next follows data tr).trans
    (congrArg (fun checks => q.1 ++ checks)
      (step_list (cycles q.2.1) cp rest runs q.2.2 a.2))

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {view : TableView admitted oracles.bundle} {placed : Placement view}

private abbrev slotSpec (p : Native oracles placed) :=
  Router.Slots.Virtual.configuredProtocolSpec p.host.exit p.registered.gathers

private abbrev suffixSpec (p : Native oracles placed) :=
  (memoryMoves p.program placed).spec

private theorem suffix_runs (p : Native oracles placed) (access : Openings.ColumnAccess view)
    (y : CycleResult p.host p.source.links placed) :
    (withoutInteger p.source p.absent access y).Follows (suffixSpec p) :=
  memory_follows_all p.source p.absent access y

set_option maxHeartbeats 800000 in
private theorem selected_lists (p : Native oracles placed) (access : Openings.ColumnAccess view)
    (i : Router.Slots.Input ⟨admitted.logT⟩) (data : oracles.bundle.Data)
    {tail : OracleProtocolSpec} (tr : OracleTranscript tail) (start : Batches oracles.bundle)
    (same : start = p.source.withSlots p.binding i (p.source.noIntegerScript p.absent access))
    (h : start.Follows tail) :
    let later := FreeM.append p.source.checkedSpec fun _ => suffixSpec p
    ∃ eq : tail = FreeM.append (slotSpec p) (fun _ => later),
      let a := Generic.Transcript.split (slotSpec p) (fun _ => later) (eq ▸ tr)
      let b := Generic.Transcript.split p.source.checkedSpec (fun _ => suffixSpec p) a.2
      let q := (Router.Slots.Virtual.configuredProtocol ⟨admitted.logT⟩ p.source.routing
        p.host.exit p.registered.gathers i).eval data a.1
      let y := (p.source.run (p.binding.statement q.2.1)).eval q.2.2 b.1
      ((start.run tail h).eval data tr).1 = q.1 ++ (y.1 ++
        (((withoutInteger p.source p.absent access y.2.1).run (suffixSpec p)
          (suffix_runs p access y.2.1)).eval y.2.2 b.2).1) := by
  subst start
  exact two_lists (s := slotSpec p) (t := p.source.checkedSpec) (u := suffixSpec p)
    (Router.Slots.Virtual.configuredProtocol ⟨admitted.logT⟩ p.source.routing
      p.host.exit p.registered.gathers i)
    (fun out => p.source.run (p.binding.statement out))
    (PhaseMap.hosted .routerSlots 2) p.source.checkedPhases
    (withoutInteger p.source p.absent access) (suffix_runs p access) data tr h

private abbrev passed (checks : List VerifierCheck) :=
  (checks.takeWhile VerifierCheck.holds).length

private theorem passed_le (xs : List VerifierCheck) : passed xs ≤ xs.length := by
  induction xs with
  | nil => exact le_rfl
  | cons x xs ih =>
    obtain ⟨name, b⟩ := x
    cases b
    · exact Nat.zero_le _
    · exact Nat.succ_le_succ ih

private theorem passed_append (xs ys : List VerifierCheck) :
    passed (xs ++ ys) =
      if xs.all VerifierCheck.holds then xs.length + passed ys else passed xs := by
  induction xs with
  | nil => exact (Nat.zero_add _).symm
  | cons x xs ih =>
    obtain ⟨name, b⟩ := x
    cases b
    · rfl
    · change (passed (xs ++ ys)).succ =
        if xs.all VerifierCheck.holds then xs.length.succ + passed ys else (passed xs).succ
      rw [ih]
      split <;> omega

private theorem passed_length (xs : List VerifierCheck) (h : xs.all VerifierCheck.holds = true) :
    passed xs = xs.length := by
  have e := passed_append xs []
  rw [List.append_nil, ite_eq_left h] at e
  exact e

/-- The pending split is the first cycle check. The terminal precedes the
crossing draw, while a later suffix failure leaves that draw in the prefix. -/
private def cycleCut (n k start batch total : ℕ) : ℕ :=
  if k ≤ start then 0 else if k = start + (n + 3) then batch else total

private theorem rejected (n : ℕ) (outer full : List VerifierCheck)
    (layout : full = outer ++ [⟨"misaligned value identity", false⟩]) :
    full.all VerifierCheck.holds = false ∧
    passed full = (if outer.all VerifierCheck.holds then outer.length else passed outer) ∧
    ∀ batch total, cycleCut n (passed full) outer.length batch total = 0 := by
  rw [layout, passed_append, List.all_append]
  refine ⟨?_, rfl, ?_⟩
  · cases outer.all VerifierCheck.holds <;> rfl
  · intro batch total
    unfold cycleCut
    apply ite_eq_left
    split
    · exact le_rfl
    · exact passed_le outer

private theorem classify_cut (n a b i j k batch total : ℕ) (x y z : Bool)
    (hi : i ≤ a) (hj : j ≤ b) :
    cycleCut n (if x then
        if y then
          if z then a + b + (n + 5) + k else a + b + (n + 3)
        else a + j
        else i) (a + b) batch total =
      if x && y then (if z then total else batch) else 0 := by
  cases x with
  | false =>
    change cycleCut n i (a + b) batch total = 0
    unfold cycleCut
    exact ite_eq_left (by omega)
  | true =>
    cases y with
    | false =>
      change cycleCut n (a + j) (a + b) batch total = 0
      unfold cycleCut
      exact ite_eq_left (by omega)
    | true =>
      cases z with
      | false =>
        change cycleCut n (a + b + (n + 3)) (a + b) batch total = batch
        unfold cycleCut
        rw [ite_eq_right (by omega : ¬a + b + (n + 3) ≤ a + b), ite_eq_left rfl]
      | true =>
        change cycleCut n (a + b + (n + 5) + k) (a + b) batch total = total
        unfold cycleCut
        split_ifs <;> omega

private theorem at_cycle (outer slots cycles suffix full : List VerifierCheck)
    (layout : full = outer ++ (slots ++ (cycles ++ suffix)))
    {i : ℕ} {check : VerifierCheck} (site : cycles[i]? = some check) :
    full[outer.length + slots.length + i]? = some check := by
  have bound := (List.getElem?_eq_some_iff.mp site).choose
  rw [layout, ← List.append_assoc outer slots, ← List.length_append,
    List.getElem?_append_right (Nat.le_add_right _ _), Nat.add_sub_cancel_left,
    List.getElem?_append_left bound]
  exact site

private theorem stages (n : ℕ) (outer slots cycles suffix full : List VerifierCheck)
    (layout : full = outer ++ (slots ++ (cycles ++ suffix)))
    (pos : passed cycles = if cycles.all VerifierCheck.holds then n + 5 else n + 3)
    (site : cycles[n + 3]? = some ⟨"router cycles", cycles.all VerifierCheck.holds⟩) :
    let start := outer.length + slots.length
    let ok := cycles.all VerifierCheck.holds
    (full.all VerifierCheck.holds = true ↔ outer.all VerifierCheck.holds = true ∧
      slots.all VerifierCheck.holds = true ∧ ok = true ∧ suffix.all VerifierCheck.holds = true) ∧
    passed full = (if outer.all VerifierCheck.holds then
      if slots.all VerifierCheck.holds then
        if ok then start + (n + 5) + passed suffix else start + (n + 3)
      else outer.length + passed slots
      else passed outer) ∧
    full[start + (n + 3)]? = some ⟨"router cycles", ok⟩ ∧
    ∀ batch total, cycleCut n (passed full) start batch total =
      if outer.all VerifierCheck.holds && slots.all VerifierCheck.holds then
        (if ok then total else batch) else 0 := by
  intro start ok
  have endPos : passed (cycles ++ suffix) =
      if ok then n + 5 + passed suffix else n + 3 := by
    rw [passed_append]
    by_cases h : cycles.all VerifierCheck.holds = true
    · have size := (passed_length cycles h).symm.trans pos
      simp only [ok, ite_eq_left h] at size ⊢
      rw [size]
    · simp only [ok, ite_eq_right h, pos]
  have first : passed full = (if outer.all VerifierCheck.holds then
      if slots.all VerifierCheck.holds then
        if ok then start + (n + 5) + passed suffix else start + (n + 3)
      else outer.length + passed slots
      else passed outer) := by
    rw [layout, passed_append outer, passed_append slots, endPos]
    unfold start
    split_ifs <;> omega
  refine ⟨?_, first, ?_, ?_⟩
  · simp only [layout, List.all_append, Bool.and_eq_true, ok]
  · exact at_cycle outer slots cycles suffix full layout site
  · intro batch total
    rw [first]
    exact classify_cut n outer.length slots.length (passed outer) (passed slots)
      (passed suffix) batch total (outer.all VerifierCheck.holds) (slots.all VerifierCheck.holds)
      ok (passed_le outer) (passed_le slots)

private theorem pending_site (p : Native oracles placed) (out : p.Statement)
    (data : oracles.bundle.Data) (tr : OracleTranscript p.source.checkedSpec)
    (splitOK : p.registered.splits (domain := ⟨admitted.logT⟩) (exit := p.host.exit) out = true) :
    ((p.source.run (p.binding.statement out)).eval data tr).1[0]? =
      some ⟨"ProofShape: pending split", true⟩ := by
  obtain ⟨_, _, checks, _⟩ := CycleSource.batch_rejection p.source p.cycle_dimensions
    (p.binding.statement out) data tr
  rw [checks]
  exact congrArg (fun b => some (⟨"ProofShape: pending split", b⟩ : VerifierCheck)) splitOK

private def accounted (p : Native oracles placed) (tc : OracleTranscript p.source.checkedSpec)
    (stop : ℕ) (paid : List Ledger.Epoch1.Node) : Prop :=
  let sh := p.cycleProjection
  let nodes := challengeNodesOn oracleRoles p.source.checkedSpec (Generic.Transcript.path tc)
  (sh.cycleEvents.flatMap Event.nodes).take stop = paid ∧
    (∑ c ∈ nodes.filter (fun c => before c < stop ∧ p.source.checkedPhases c ≠ none),
      (((cycleRows (checkedCycleEvents sh))[before c]?).map
        fun row => row.2.price.error).getD 0) =
      (paid.map fun node => node.price.error).sum ∧
    (paid.map fun node => node.price.error).sum ≤
      (((checkedCycleEvents sh).flatMap Event.nodes).map fun node => node.price.error).sum

private theorem before_cycles (p : Native oracles placed)
    (tc : OracleTranscript p.source.checkedSpec) : accounted p tc 0 [] := by
  simp [accounted]

private theorem local_cut (n k batch total : ℕ) (ok : Bool)
    (pos : k = if ok then n + 5 else n + 3) :
    (if k = 0 then 0 else if k = n + 3 then batch else total) =
      if ok then total else batch := by
  rw [pos]
  cases ok <;> simp

private theorem restrict_charges (p : Native oracles placed)
    (tc : OracleTranscript p.source.checkedSpec) (k batch total stop : ℕ)
    (ok reached : Bool) (paid : List Ledger.Epoch1.Node)
    (pos : k = if ok then admitted.logT + 5 else admitted.logT + 3)
    (cut : stop = if reached then (if ok then total else batch) else 0)
    (raw : accounted p tc
      (if k = 0 then 0 else if k = admitted.logT + 3 then batch else total) paid) :
    accounted p tc stop (if reached then paid else []) := by
  rw [cut]
  cases reached with
  | false => exact before_cycles p tc
  | true =>
    rw [local_cut _ _ _ _ _ pos] at raw
    exact raw

set_option maxHeartbeats 2000000 in
/-- Split a full no-M transcript using the builder and schedule fixed before
column access. Registration errors carry the rejected family response. For a
successful pair, the passing prefix of the complete check list charges no
cycles before slot success, the batch at terminal failure, and all checked
cycle events after terminal success, even on a failing suffix.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem outer_cycles (placed : Placement view)
    (program : Memory.Bytecode.NativeConfiguration admitted)
    (configuration : program.configuration = placed.frame.registration.configuration)
    (scope : program.configuration.InScope = true)
    (noInteger : placed.frame.placement.integer.isSome = false)
    (pointer : Straddle.Family → ℕ → ℕ) :
    let src := Placed.fixed placed program pointer
    let fixed := outer_registration (oracles := oracles) placed program configuration scope
      noInteger pointer
    let schedule := uniform_schedule (oracles := oracles) placed program configuration scope
      noInteger pointer
    let tail := schedule.choose.spec
    ∀ (data : oracles.bundle.Data)
      (tr : OracleTranscript (FreeM.append (OracleProtocolSpec.challenge
        (Fin (6 + admitted.logT) → F128) (hostProtocolSpec (outerShape admitted.logT) []))
        fun _ => bothSpec placed.frame tail)) (access : Openings.ColumnAccess view),
    let outer : Script oracles.bundle oracles.bundle (HostOutput (outerShape admitted.logT) [])
        (OracleProtocolSpec.challenge (Fin (6 + admitted.logT) → F128)
          (hostProtocolSpec (outerShape admitted.logT) [])) :=
      Choreo.challenge (Fin (6 + admitted.logT) → F128) fun tau =>
        hostProtocol (routedPart (bundle := oracles.bundle) (outerWitness placed program) tau)
          (shapes := []) noMembers ![0]
    let parts := Generic.Transcript.split (OracleProtocolSpec.challenge
      (Fin (6 + admitted.logT) → F128) (hostProtocolSpec (outerShape admitted.logT) []))
      (fun _ => bothSpec placed.frame tail) tr
    let o := outer.eval data parts.1
    let input := slotInput (domain := ⟨admitted.logT⟩) (shapes := []) o.2.1
    let response := readBoth placed.frame tail parts.2
    let full := ((fromOuter placed noInteger program configuration access src fixed.choose tail
      (schedule.choose_spec access)).eval data tr).1
    (∀ bad, response = .error bad →
      full = o.1 ++ [⟨"misaligned value identity", false⟩] ∧
      full.all VerifierCheck.holds = false ∧
      passed full = (if o.1.all VerifierCheck.holds then o.1.length else passed o.1) ∧
      ∀ batch total, cycleCut admitted.logT (passed full) o.1.length batch total = 0) ∧
    ∀ (samples : Selections placed.frame) (rest : OracleTranscript tail),
    response = .ok (samples, rest) →
    let p : Native oracles placed :=
      { program := program
        configuration := configuration
        scope := scope
        absent := noInteger
        load := samples.load.entry src
        store := samples.store.entry src
        loadKind := samples.load.kind src
        storeKind := samples.store.kind src
        layout := layout (noM (oracles := oracles) placed noInteger) src samples }
    let later := FreeM.append p.source.checkedSpec fun _ => suffixSpec p
    ∃ eq : tail = FreeM.append (slotSpec p) (fun _ => later),
      let a := Generic.Transcript.split (slotSpec p) (fun _ => later) (eq ▸ rest)
      let b := Generic.Transcript.split p.source.checkedSpec (fun _ => suffixSpec p) a.2
      let q := (Router.Slots.Virtual.configuredProtocol ⟨admitted.logT⟩ p.source.routing
        p.host.exit p.registered.gathers input).eval o.2.2 a.1
      let y := (p.source.run (p.binding.statement q.2.1)).eval q.2.2 b.1
      let suffix := (((withoutInteger p.source p.absent access y.2.1).run (suffixSpec p)
        (suffix_runs p access y.2.1)).eval y.2.2 b.2).1
      let start := o.1.length + q.1.length
      let ok := y.1.all VerifierCheck.holds
      let reached := o.1.all VerifierCheck.holds && q.1.all VerifierCheck.holds
      let batch := (Generic.Transcript.split (p.host.runSpec p.source.checkedBatch)
        (fun _ => FreeM.append p.host.afterBatchSpec fun _ => OracleProtocolSpec.done) b.1).1
      let batchCount :=
        (challengeNodesOn oracleRoles (p.host.runSpec p.source.checkedBatch) batch.path).card
      let total :=
        (challengeNodesOn oracleRoles p.source.checkedSpec (Generic.Transcript.path b.1)).card
      let stop := cycleCut admitted.logT (passed full) start batchCount total
      let sh := p.cycleProjection
      let paid := (if ok then checkedCycleEvents sh else cycleBatchEvents sh).flatMap Event.nodes
      full = o.1 ++ (q.1 ++ (y.1 ++ suffix)) ∧
      q.2.2 = o.2.2 ∧
      p.registered.splits (domain := ⟨admitted.logT⟩) (exit := p.host.exit) q.2.1 = true ∧
      (full.all VerifierCheck.holds = true ↔ o.1.all VerifierCheck.holds = true ∧
        q.1.all VerifierCheck.holds = true ∧ ok = true ∧ suffix.all VerifierCheck.holds = true) ∧
      passed full = (if o.1.all VerifierCheck.holds then
        if q.1.all VerifierCheck.holds then
          if ok then start + (admitted.logT + 5) + passed suffix else start + (admitted.logT + 3)
        else o.1.length + passed q.1
        else passed o.1) ∧
      full[start]? = some ⟨"ProofShape: pending split", true⟩ ∧
      full[start + (admitted.logT + 3)]? = some ⟨"router cycles", ok⟩ ∧
      stop = (if reached then (if ok then total else batchCount) else 0) ∧
      accounted p b.1 stop (if reached then paid else []) := by
  intro src fixed schedule tail data tr access outer parts o input response full
  have layout : full = o.1 ++
      response.toOption.elim [(⟨"misaligned value identity", false⟩ : VerifierCheck)]
        (fun path => (((withoutM placed noInteger program configuration access src
          path.1 (fixed.choose path.1) input).run tail
          (schedule.choose_spec access path.1 input)).eval o.2.2 path.2).1) :=
    (fixed.choose_spec.2 tail data tr).2 access (schedule.choose_spec access)
  constructor
  · intro bad h
    rw [h] at layout
    exact ⟨layout, rejected admitted.logT o.1 full layout⟩
  · intro samples rest h p later
    rw [h] at layout
    let initial := withoutM placed noInteger program configuration access src samples
      (fixed.choose samples) input
    have same : initial = p.source.withSlots p.binding input
        (p.source.noIntegerScript p.absent access) :=
      (fixed.choose_spec.1 samples).2 access input
    obtain ⟨eq, lists⟩ := selected_lists p access input o.2.2 rest initial same
      (schedule.choose_spec access samples input)
    refine ⟨eq, ?_⟩
    intro a b q y suffix start ok reached batch batchCount total stop sh paid
    have combined : full = o.1 ++ (q.1 ++ (y.1 ++ suffix)) :=
      layout.trans (congrArg (fun checks => o.1 ++ checks) lists)
    have registered := registered_charges (oracles := oracles) placed program configuration
      scope noInteger pointer samples data parts.1
    obtain ⟨kept, splitOK, pos, site, taken, price, bound, _⟩ :=
      registered.2.2.2.2.choose_spec.2.2 a.1 b.1
    obtain ⟨verdict, first, terminal, cuts⟩ :=
      stages admitted.logT o.1 q.1 y.1 suffix full combined pos site
    have cut : stop = (if reached then (if ok then total else batchCount) else 0) :=
      cuts batchCount total
    have pending := pending_site p q.2.1 q.2.2 b.1 splitOK
    refine ⟨combined, kept, splitOK, verdict, first,
      at_cycle o.1 q.1 y.1 suffix full combined pending, terminal, cut, ?_⟩
    exact restrict_charges p b.1 (passed y.1) batchCount total stop ok reached paid
      pos cut ⟨taken, price, bound⟩

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
