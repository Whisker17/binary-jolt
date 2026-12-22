import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Run
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.OuterCycles
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.SelectedNative
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Statements.Join
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.HostOutput

/-!
# The checked native reduction on the original sheets

The explicit schedule of `selected_native` determines the transcript type.
A successful registration supplies the unread transcript that lets us compare
the two schedules for the same builder. A rejected response needs no such suffix.
The assigned prefix counts cycle challenges only.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Integer.Bridge Hosted Router.Cycles Ledger Ledger.Epoch1
open Reduce.Cycles (TableView)
open Choreo (VerifierCheck)
open Spec.Epoch1 (PlacedHeader)
open private Configured.LinkProof.core_keeps from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Run
open private Integer.Bridge.JoinHost.checkedProtocol_keeps Integer.Bridge.JoinHost.bind_data
  Integer.Bridge.JoinHost.drawVector_data Integer.Bridge.JoinHost.bigintPrepare_data
  Integer.Bridge.JoinHost.productRounds_data from
  BinaryJoltQed.Piop.Integer.Bridge.Proofs.Statements.Join
open private readBoth from BinaryJoltQed.Piop.Composition.Proofs.Reduction.OuterRegistration
open private tailMoves from BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule
open private same_schedule slotSpec suffixSpec suffix_runs selected_lists passed cycleCut
  rejected stages pending_site at_cycle accounted restrict_charges from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.OuterCycles

section Data

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {host : JoinHost admitted oracles} {view : TableView admitted oracles.bundle}
    {placed : Placement view}

private theorem outer_data {B : OracleBundle} {n : ℕ}
    (part : (Fin (6 + n) → F128) → NativePart B (outerShape n)) (data : B.Data)
    (tr : OracleTranscript (OracleProtocolSpec.challenge (Fin (6 + n) → F128)
      (hostProtocolSpec (outerShape n) []))) :
    let outer : Script B B (HostOutput (outerShape n) [])
        (OracleProtocolSpec.challenge (Fin (6 + n) → F128) (hostProtocolSpec (outerShape n) [])) :=
      Choreo.challenge (Fin (6 + n) → F128) fun tau =>
        hostProtocol (part tau) (shapes := []) noMembers ![0]
    (outer.eval data tr).2.2 = data := by
  intro outer
  obtain ⟨tau, body⟩ := tr
  exact Reduce.Cycles.host_data (part tau) (ss := []) noMembers ![0] data body

set_option maxHeartbeats 600000 in
private theorem checked_data {S : Type} {phase : Option LinkPhase}
    (native : NativeConfiguration admitted oracles S phase) (fits members : Bool)
    (x : S) (data : oracles.bundle.Data)
    (tr : OracleTranscript (configuredProtocolSpec admitted.logT phase
      (native.batch.withHosted admitted none).count (native.batch.withHosted admitted none).Opening)) :
    ((checkedProtocol admitted fits members phase native none x).eval data tr).2.2 = data := by
  have same := (Integer.Bridge.JoinHost.checkedProtocol_keeps native fits members x data tr).1
  refine (congrArg Prod.snd same).trans ?_
  cases phase with
  | none =>
    exact Configured.LinkProof.core_keeps (native.batch.withHosted admitted none)
      (native.batch.firstRouter admitted none) x data tr
  | some phase =>
    let tail := fun _ : Path (linkPhaseSpec phase) =>
      configuredCoreSpec admitted.logT (native.batch.withHosted admitted none).count
        (native.batch.withHosted admitted none).Opening
    rw [configuredProtocol, ← Generic.Transcript.append_split _ tail tr]
    dsimp only [Choreo.withInputOracles]
    generalize Generic.Transcript.split _ tail tr = parts
    rcases parts with ⟨⟨draws, targets, ⟨⟩⟩, body⟩
    erw [Choreo.eval_bind]
    exact Configured.LinkProof.core_keeps (native.batch.withHosted admitted none)
      (native.batch.firstRouter admitted none) (LinkedInput.mk x draws targets) data body

set_option maxHeartbeats 600000 in
private theorem batch_data (batch : host.Batch) (x : host.Statement) (data : oracles.bundle.Data)
    (tr : OracleTranscript (host.runSpec batch)) :
    ((host.runWith batch x).eval data tr).2.2 = data := by
  unfold JoinHost.runWith
  erw [Choreo.eval_check]
  refine Integer.Bridge.JoinHost.bind_data (first := checkedProtocol admitted host.registered.bigintFits
    host.membersOpen host.phase batch.toNativeConfiguration none x)
    (checked_data batch.toNativeConfiguration host.registered.bigintFits host.membersOpen x data) ?_
  intros
  rfl

private theorem after_data (out : host.Output) (data : oracles.bundle.Data)
    (tr : OracleTranscript host.afterBatchSpec) :
    ((host.afterBatch out).eval data tr).2.2 = data := by
  unfold JoinHost.afterBatch
  refine Integer.Bridge.JoinHost.bind_data (first := drawVector oracles.bundle host.families.crossingCount ())
    (Integer.Bridge.JoinHost.drawVector_data _ data) ?_
  intro betas t
  refine Integer.Bridge.JoinHost.bind_data (first := bigintPrepare oracles.bundle (host.prepareBigint out)
    host.registered.bigintDrawCount ())
    (Integer.Bridge.JoinHost.bigintPrepare_data _ _ data) ?_
  intro bigint u
  refine Integer.Bridge.JoinHost.bind_data (first := productRounds oracles.bundle host.advicePresent
    (fun index tables => (host.honestCounts out tables).getD index 0) 0 host.productShape ())
    (Integer.Bridge.JoinHost.productRounds_data _ _ _ _ data) ?_
  intros
  rfl

set_option maxHeartbeats 800000 in
private theorem cycle_data (s : CycleSource host placed) (x : host.Statement)
    (data : oracles.bundle.Data) (tr : OracleTranscript s.checkedSpec) :
    ((s.run x).eval data tr).2.2 = data := by
  unfold CycleSource.run
  refine Integer.Bridge.JoinHost.bind_data (first := host.runWith s.checkedBatch x)
    (batch_data (host := host) s.checkedBatch x data) ?_
  intro checked t
  let out := (keyBatch host s.links).toBatch.result checked
  refine Integer.Bridge.JoinHost.bind_data (first := host.afterBatch out)
    (after_data (host := host) out data) ?_
  intros
  rfl

end Data

/-- Compare the evaluations of one selected continuation on its actual unread transcript.
The transcript and data supply the intermediate outputs required by `same_schedule`. -/
private theorem same_tail_eval {B : OracleBundle} (start : Batches B)
    {s t : OracleProtocolSpec} (hs : start.Follows s) (ht : start.Follows t)
    (data : B.Data) (rest : OracleTranscript s) :
    ∃ e : s = t, (start.run s hs).eval data rest = (start.run t ht).eval data (e ▸ rest) := by
  have e := same_schedule start hs ht data rest
  subst t
  exact ⟨rfl, rfl⟩

set_option maxHeartbeats 2000000 in
/-- Apply to the reader, indices and schedule proof returned by `selected_native`.
Every check is evaluated on the supplied sheets and transcript. Only a successful
registration has a slot transcript. Only the passing prefix determines which
cycle challenges are charged, even when the memory suffix rejects.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem native_checks (f : PlacedHeader) (admitted : Admitted)
    (program : Memory.Bytecode.NativeConfiguration admitted)
    (ht : f.logT = admitted.logT) (hr : f.logKRam = admitted.logKRam)
    (hw : f.widths = admitted.widths)
    (configuration : program.configuration = f.registration.configuration)
    (inside : f.registration.configuration.InScope = true)
    (noInteger : f.placement.integer.isSome = false) :
    let oracles := Original.oracles f admitted ht
    let placed := Original.placement f admitted ht hr hw
    let access := Original.access f admitted
    let pointer : Straddle.Family → ℕ → ℕ := fun _ _ => 0
    let src := Placed.fixed placed program pointer
    let scope : program.configuration.InScope = true :=
      (congrArg Bytecode.Configuration.InScope configuration).trans inside
    let fixed := outer_registration (oracles := oracles) placed program configuration scope
      noInteger pointer
    let schedule := uniform_schedule (oracles := oracles) placed program configuration scope
      noInteger pointer
    let tail := (tailMoves (oracles := oracles) program placed).spec
    let initial := fun samples : Selections f =>
      withoutM (oracles := oracles) placed noInteger program configuration access src samples
        (fixed.choose samples)
    let pre := OracleProtocolSpec.challenge (Fin (6 + admitted.logT) → F128)
      (hostProtocolSpec (outerShape admitted.logT) [])
    ∀ (follows : ∀ samples input, (initial samples input).Follows tail)
      (data : f.Sheets) (tr : OracleTranscript (FreeM.append pre fun _ => bothSpec f tail)),
    let outer : Script oracles.bundle oracles.bundle (HostOutput (outerShape admitted.logT) []) pre :=
      Choreo.challenge (Fin (6 + admitted.logT) → F128) fun tau =>
        hostProtocol (routedPart (bundle := oracles.bundle)
          (outerWitness (oracles := oracles) placed program) tau) (shapes := []) noMembers ![0]
    let parts := Generic.Transcript.split pre (fun _ => bothSpec f tail) tr
    let o := outer.eval data parts.1
    let input := slotInput (domain := ⟨admitted.logT⟩) (shapes := []) o.2.1
    let response := readBoth f tail parts.2
    let full := ((fromOuter (oracles := oracles) placed noInteger program configuration access
      src fixed.choose tail follows).eval data tr).1
    o.2.2 = data ∧
    (∀ bad, response = .error bad →
      full = o.1 ++ [⟨"misaligned value identity", false⟩] ∧
      full.all VerifierCheck.holds = false ∧
      passed full = (if o.1.all VerifierCheck.holds then o.1.length else passed o.1) ∧
      ∀ batch total, cycleCut admitted.logT (passed full) o.1.length batch total = 0) ∧
    ∀ (samples : Selections f) (rest : OracleTranscript tail),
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
    cycleHost (noM (oracles := oracles) placed noInteger) src samples (fixed.choose samples) =
      p.host ∧
    initial samples input = p.source.withSlots p.binding input
      (p.source.noIntegerScript p.absent access) ∧
    (∃ e : tail = schedule.choose.spec,
      ((initial samples input).run tail (follows samples input)).eval o.2.2 rest =
        ((initial samples input).run schedule.choose.spec
          (schedule.choose_spec access samples input)).eval o.2.2 (e ▸ rest)) ∧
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
      p.host.slots (p.binding.statement q.2.1) = q.2.1 ∧
      y.2.1.after.output = (keyBatch p.host p.source.links).joinOutput y.2.1.result ∧
      q.2.2 = o.2.2 ∧ y.2.2 = q.2.2 ∧ y.2.2 = data ∧
      p.source.trace y.2.2 = oracles.trace data ∧
      p.rows y.2.2 = (f.decodeTable data .load).live ++ (f.decodeTable data .store).live ∧
      p.source.routed y.2.2 = outerWitness (oracles := oracles) placed program data ∧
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
  intro oracles placed access pointer src scope fixed schedule tail initial pre
    follows data tr outer parts o input response full
  have origin : o.2.2 = data := outer_data (B := oracles.bundle) (n := admitted.logT)
    (routedPart (bundle := oracles.bundle) (outerWitness (oracles := oracles) placed program))
    data parts.1
  have layout : full = o.1 ++
      response.toOption.elim [(⟨"misaligned value identity", false⟩ : VerifierCheck)]
        (fun path => (((initial path.1 input).run tail (follows path.1 input)).eval
          o.2.2 path.2).1) :=
    (fixed.choose_spec.2 tail data tr).2 access follows
  refine ⟨origin, ?_, ?_⟩
  · intro bad h
    rw [h] at layout
    exact ⟨layout, rejected admitted.logT o.1 full layout⟩
  · intro samples rest h p later
    rw [h] at layout
    have same : initial samples input = p.source.withSlots p.binding input
        (p.source.noIntegerScript p.absent access) :=
      (fixed.choose_spec.1 samples).2 access input
    obtain ⟨eq, lists⟩ := selected_lists p access input o.2.2 rest (initial samples input) same
      (follows samples input)
    refine ⟨(fixed.choose_spec.1 samples).1, same,
      same_tail_eval (initial samples input) (follows samples input)
        (schedule.choose_spec access samples input) o.2.2 rest, eq, ?_⟩
    intro a b q y suffix start ok reached batch batchCount total stop sh paid
    have combined : full = o.1 ++ (q.1 ++ (y.1 ++ suffix)) :=
      layout.trans (congrArg (fun checks => o.1 ++ checks) lists)
    obtain ⟨kept, splitOK, pos, site, taken, price, bound⟩ :=
      p.cycle_charges input o.2.2 a.1 b.1
    have unchanged : y.2.2 = q.2.2 :=
      cycle_data p.source (p.binding.statement q.2.1) q.2.2 b.1
    have original : y.2.2 = data := unchanged.trans (kept.trans origin)
    have trace := (congrArg p.source.trace original).trans
      (Original.trace_eq f admitted ht hr hw p.source data)
    have rows := (congrArg p.rows original).trans (Original.native_rows p data)
    obtain ⟨verdict, first, terminal, cuts⟩ :=
      stages admitted.logT o.1 q.1 y.1 suffix full combined pos site
    have cut : stop = (if reached then (if ok then total else batchCount) else 0) :=
      cuts batchCount total
    have pending := pending_site p q.2.1 q.2.2 b.1 splitOK
    refine ⟨combined, p.binding.keeps q.2.1, y.2.1.same, kept, unchanged, original, trace, rows,
      congrArg p.source.routed original, splitOK, verdict, first,
      at_cycle o.1 q.1 y.1 suffix full combined pending, terminal, cut, ?_⟩
    exact restrict_charges p b.1 (passed y.1) batchCount total stop ok reached paid
      pos cut ⟨taken, price, bound⟩

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
