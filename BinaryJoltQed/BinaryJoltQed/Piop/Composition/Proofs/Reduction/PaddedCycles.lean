import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ActiveWeights
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.GatherApplication
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.InactiveStore

/-!
# Checked crossing cycles before the store padding test

The slot return fixes the pending split, the RAM coefficient and the port
fields. The earlier store opening stays on the original datum. Only rank
interpretation uses the mask. The memory continuation protects the combined
weight equations at the returned betas and starts at the first unread batch.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open scoped ENNReal
open Interactive Interaction OracleComp PFunctor FreeM Verifier Verifier.Transcript
open Router.Cycles Integer.Bridge Integer.Bridge.AdapterProofs Ledger Ledger.Epoch1
open Router.Slots (Checked Errors)
open Router.Slots.Virtual (VirtualOutput ConfiguredOutput honestPortFields)
open CrossingWeight (Separate Combined after_checked after_facts after_error)
open Memory.Bytecode.HostComposition (errors)
open Reduce.Cycles (TableView)
open Reduce.Ports (occupiedFamilies)
open BinaryDraws (price)
open Straddle (Family ValueFields)
open FinalGather (History)
open private Integer.Bridge.JoinHost.runWith_sound from
  BinaryJoltQed.Piop.Integer.Bridge.Proofs.Statements.Join
open private Router.Slots.Checked.rejected from
  BinaryJoltQed.Piop.Router.Slots.Proofs.GatherSoundness
open private checked_contract checked_members split_sum carry_checked checked_step cycle_coverage from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.StagedBind
open private cycle_data from BinaryJoltQed.Piop.Composition.Proofs.Reduction.CheckedOuter
open private bound_projection virtual_projection virtual_type staged_split from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.EvaluatedSlot
open private occupied_gathers linked_folds from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.OccupiedBind
open private Native.crossing_shape from BinaryJoltQed.Piop.Composition.Proofs.Reduction.NativeJoin
open private cycle_wire from BinaryJoltQed.Piop.Composition.Proofs.Reduction.OccupiedWeights
open private slot_alpha from BinaryJoltQed.Piop.Composition.Proofs.Reduction.RamExit
open private memoryMoves from BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

variable {a : Admitted} {o : ConfiguredOracles a} {view : TableView a o.bundle}
    {placed : Placement view} {host : JoinHost a o}

set_option maxHeartbeats 1000000 in
/-- The two separate equations are used at the configured batch return,
before the vector draw. Its child retains only the combined equations. -/
private theorem live_cycle (source : CycleSource host placed) (stmt : host.Statement)
    (d : o.bundle.Data) (linkError : ℝ≥0∞)
    (terminal : (source.checkedBatch.batch.withHosted a none).TerminalAgrees)
    (links : LinkPhaseSound linkError host.phase source.checkedBatch.toNativeConfiguration none) :
    Checked (source.run stmt) d
      ((stmt, d) ∈ configuredInputLanguage host.phase source.checkedBatch.toNativeConfiguration none)
      (LivePost source) (cycleWeightError source linkError) := by
  have sound := Integer.Bridge.JoinHost.runWith_sound host source.checkedBatch linkError
    (configured_round_by_round_sound a o host.Statement host.phase
      source.checkedBatch.toNativeConfiguration none linkError terminal
      (checked_contract source) links)
  let claims := configuredOutputLanguage source.checkedBatch.toNativeConfiguration none
  have batch : Checked (host.runWith source.checkedBatch stmt) d
      ((stmt, d) ∈ configuredInputLanguage host.phase source.checkedBatch.toNativeConfiguration none)
      (fun y data => (y, data) ∈ claims) (host.runRoundError linkError source.checkedBatch) :=
    Router.Slots.Checked.of_sound sound id (fun _ h => h)
  unfold CycleSource.run
  refine Router.Slots.Checked.bind_evaluated
    (q := FreeM.append host.afterBatchSpec fun _ => OracleProtocolSpec.done)
    (cost := errors (q := OracleProtocolSpec.done) (after_error host) (fun _ => 0)) batch ?_
  intro tr _
  let result := ((host.runWith source.checkedBatch stmt).eval d tr).2
  let r := (keyBatch host source.links).batch.nativeOut a none result.1
  let out := (keyBatch host source.links).toBatch.result result.1
  let keep := LiveKeep source r result.2
  refine Router.Slots.Checked.weaken (state := keep ∧ Separate source r result.2)
    (post := LivePost source) ?_ (live_recovers_configured source stmt d tr) (fun _ _ h => h)
  refine Router.Slots.Checked.bind_evaluated (q := OracleProtocolSpec.done)
    (cost := fun _ => 0) (after_checked source r result.2 keep) ?_
  intro u passed
  let post := ((host.afterBatch out).eval result.2 u).2
  obtain ⟨same, datum, coverage, ram⟩ := after_facts out result.2 u passed
  refine ⟨.done fun hn accepted => hn ?_⟩
  have valid : LiveKeep source r post.2 ∧ Combined source r post.2 post.1.betas := accepted.2
  have preserved : post.2 = result.2 := datum
  rw [preserved] at valid
  exact ⟨valid.1, valid.2, same, preserved, coverage, ram⟩

namespace ActualGather.NoM

set_option maxHeartbeats 800000 in
/-- A successful split identifies both the joined sum used at the root
and the scalar that memory will use for every RAM registration. -/
private theorem split_facts (p : Native o placed)
    (occ : occupiedFamilies (portGeometry placed.frame) ≠ [])
    {exit : VirtualOperands.ExitShape} (same : p.host.exit = exit)
    (pack : VirtualOutput ⟨a.logT⟩ exit =
      ConfiguredOutput ⟨a.logT⟩ p.host.exit p.host.registered.gathers)
    (v : VirtualOutput ⟨a.logT⟩ exit) (d : o.bundle.Data) :
    let stmt := p.binding.statement (cast pack v)
    p.host.registered.splits (p.host.slots stmt) = true →
    p.host.registered.split v.pending v.portExit = some (p.host.joined stmt) ∧
    p.host.scalarAlpha stmt = v.alpha ∧
    ((stmt, d) ∈ configuredInputLanguage p.host.phase p.source.checkedBatch.toNativeConfiguration none →
      v.port = honestPortFields a.logT p.host.registered.gathers exit v.alpha v.prefixPoint d →
      (v, d) ∈ Router.Slots.Virtual.outputLanguage p.source.routing p.host.registered.gathers exit) := by
  subst exit
  intro stmt passed
  have present := occupied_gathers p occ
  obtain ⟨_, split, parts⟩ := bound_projection p.binding rfl present pack v
  have existsSplit : (p.host.registered.ofOutput v).isSome := split.symm.trans passed
  obtain ⟨xs, hx⟩ := Option.isSome_iff_exists.mp existsSplit
  have hj : p.host.joined stmt = xs := parts.trans (by rw [hx]; rfl)
  have actual : p.host.registered.split v.pending v.portExit = some (p.host.joined stmt) := by
    rw [hj]
    exact hx
  have crossings : p.host.registered.crossings ≠ [] := by
    have order : p.host.registered.crossings.map (·.family) =
        occupiedFamilies (portGeometry placed.frame) := p.layout.1
    intro empty
    rw [empty, List.map_nil] at order
    exact occ order.symm
  refine ⟨actual, slot_alpha p stmt v crossings actual, ?_⟩
  intro input fields
  obtain ⟨linked, eq, native, joint⟩ := checked_members p.source stmt d input
  have slot : Join.slotOutput (domain := ⟨a.logT⟩) (exit := p.host.exit)
      p.host.registered.gathers (p.host.slots stmt) = v.toOutput :=
    (virtual_projection p.host.registered.gathers present pack v).1
  refine ⟨linked_folds p v d stmt linked eq slot native, ?_⟩
  have sum := split_sum p.host (p.host.joined stmt) d (Join.split_providers _ _ _ actual) joint
  have fits : ∀ g ∈ p.host.registered.gathers, g.Fits p.host.exit :=
    (Native.crossing_shape a.logT p.load p.store p.loadKind p.storeKind).2.2.2
  exact (Join.join_claim_iff (domain := ⟨a.logT⟩) (exit := p.host.exit)
    (joined := p.host.joined stmt) (fun x => CharTwo.add_self_eq_zero x)
    p.host.registered v d actual fits fields).mp sum

/-- The remaining obligation starts at memory, only on passing cycle
evaluations. The selected statement, split, coverage and ordered RAM fields
are supplied to the continuation. The earlier opening is part of its root.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::Straddles::prefix` -/
def AtLiveMemory (p : Native o placed) (occ : occupiedFamilies (portGeometry placed.frame) ≠ [])
    (v : Result placed) (d : o.bundle.Data) (prior : Prop)
    (rest : CycleResult p.host p.source.links placed → Batches o.bundle)
    {q : OracleProtocolSpec} [Choreo.HasUniformChallenges q]
    (runs : ∀ y, (rest y).Follows q) (later : Errors q) : Prop :=
  let stmt := statement p occ v
  let ports := v.port = honestPortFields a.logT p.host.registered.gathers
    (exitOf placed) v.alpha v.prefixPoint d
  ∀ tr : OracleTranscript p.source.checkedSpec,
    let r := (p.source.run stmt).eval d tr
    let y := r.2.1
    (∀ chk ∈ r.1, chk.holds = true) → r.2.2 = d →
    y.after.output.linked.statement = stmt →
    p.host.registered.split v.pending v.portExit = some (p.host.joined stmt) →
    p.host.otherCounts y.after.output y.after.outcome = p.host.advice y.after.output →
    p.host.scalarAlpha y.after.output.linked.statement = v.alpha →
    (p.host.crossingPrefix y.after).map (fun entry => (entry.ram, entry.alpha)) =
      p.host.registered.ram.map (fun g => (g, v.alpha)) →
    Checked ((rest y).run q (runs y)) d
      (prior ∧ LivePost p.source y d ∧ ports) (fun _ _ => True) later

private theorem resume_memory (s : CycleSource host placed) (stmt : host.Statement)
    (absent : host.registered.integer = none) (d : o.bundle.Data) (alpha : F128)
    (scale : host.scalarAlpha stmt = alpha) {split : Prop} (parts : split)
    (rest : CycleResult host s.links placed → Batches o.bundle)
    {q : OracleProtocolSpec} [Choreo.HasUniformChallenges q]
    (runs : ∀ y, (rest y).Follows q) (later : Errors q)
    (mid : CycleResult host s.links placed → o.bundle.Data → Prop)
    (next : ∀ tr : OracleTranscript s.checkedSpec,
      let r := (s.run stmt).eval d tr
      let y := r.2.1
      (∀ chk ∈ r.1, chk.holds = true) → r.2.2 = d →
      y.after.output.linked.statement = stmt → split →
      host.otherCounts y.after.output y.after.outcome = host.advice y.after.output →
      host.scalarAlpha y.after.output.linked.statement = alpha →
      (host.crossingPrefix y.after).map (fun entry => (entry.ram, entry.alpha)) =
        host.registered.ram.map (fun g => (g, alpha)) →
      Checked ((rest y).run q (runs y)) d (mid y d) (fun _ _ => True) later) :
    ∀ tr : OracleTranscript s.checkedSpec,
      let r := (s.run stmt).eval d tr
      (∀ chk ∈ r.1, chk.holds = true) →
      Checked ((rest r.2.1).run q (runs r.2.1)) r.2.2
        (mid r.2.1 r.2.2) (fun _ _ => True) later := by
  intro tr r passed
  have kept : r.2.2 = d := cycle_data s stmt d tr
  have wire : r.2.1.after.output.linked.statement = stmt := (cycle_wire s stmt d tr passed).1
  have scalar := (congrArg host.scalarAlpha wire).trans scale
  have ram := host.crossingPrefix_ram r.2.1.after
  rw [scalar] at ram
  rw [kept]
  exact next tr passed kept wire parts (cycle_coverage s stmt d tr passed absent) scalar ram

set_option maxHeartbeats 1000000 in
private theorem live_step (p : Native o placed)
    (occ : occupiedFamilies (portGeometry placed.frame) ≠ [])
    (v : Result placed) (d : o.bundle.Data) (prior : Prop)
    (rest : CycleResult p.host p.source.links placed → Batches o.bundle)
    {q schedule : OracleProtocolSpec} [Choreo.HasUniformChallenges q]
    [Choreo.HasUniformChallenges schedule]
    (runs : ∀ y, (rest y).Follows q)
    (h : (p.source.staged (statement p occ v) rest).Follows schedule)
    (linkError : ℝ≥0∞) (later : Errors q) (cost : Errors schedule)
    (prices : ∀ e : schedule = FreeM.append p.source.checkedSpec (fun _ => q),
      (e ▸ cost : Errors (FreeM.append p.source.checkedSpec fun _ => q)) =
        errors (cycleWeightError p.source linkError) later)
    (terminal : (p.source.checkedBatch.batch.withHosted a none).TerminalAgrees)
    (links : LinkPhaseSound linkError p.host.phase p.source.checkedBatch.toNativeConfiguration none)
    (next : AtLiveMemory p occ v d prior rest (q := q) runs later) :
    Checked ((p.source.staged (statement p occ v) rest).run schedule h) d
      ((v, d) ∈ Router.Slots.Virtual.outputLanguage p.source.routing
        p.host.registered.gathers (exitOf placed) ∧ prior) (fun _ _ => True) cost := by
  let stmt := statement p occ v
  by_cases ok : p.host.registered.splits (p.host.slots stmt) = true
  · have same : p.host.exit = exitOf placed := congrArg Join.Families.exitShape p.families
    let pack := virtual_type (domain := ⟨a.logT⟩) same (occupied_gathers p occ)
    obtain ⟨split, alpha, recover⟩ := split_facts p occ same pack v d ok
    let ports := v.port = honestPortFields a.logT p.host.registered.gathers
      (exitOf placed) v.alpha v.prefixPoint d
    have first := carry_checked (live_cycle p.source stmt d linkError terminal links)
      (ports ∧ prior)
    have root : Checked (p.source.run stmt) d
        ((v, d) ∈ Router.Slots.Virtual.outputLanguage p.source.routing
          p.host.registered.gathers (exitOf placed) ∧ prior)
        (fun y data => prior ∧ LivePost p.source y data ∧ ports)
        (cycleWeightError p.source linkError) := by
      refine first.weaken ?_ ?_
      · rintro ⟨input, fields, earlier⟩
        exact ⟨recover input fields, earlier⟩
      · rintro _ _ ⟨earlier, live, fields⟩
        exact ⟨live, fields, earlier⟩
    refine checked_step (q := q) (schedule := schedule)
      (p.source.run stmt) p.source.checkedPhases rest runs h d
      (mid := fun y data => prior ∧ LivePost p.source y data ∧ ports)
      (err := cycleWeightError p.source linkError) later cost prices root ?_
    exact resume_memory p.source stmt rfl d v.alpha alpha split rest runs later
      (fun y data => prior ∧ LivePost p.source y data ∧ ports) next
  · exact ⟨Router.Slots.Checked.rejected fun tr success =>
      ok (staged_split p.source stmt rest h d tr success.1)⟩

/-- The rest of the selected no-M script, with the same column access,
at the price of just the rows following the cycle stage. -/
def LiveSuffix (base : Native o placed) (rows : List (ℕ × Ledger.Epoch1.Node))
    (occ : occupiedFamilies (portGeometry placed.frame) ≠ [])
    (route : Family → ℕ → ℕ) (access : Openings.ColumnAccess view)
    (xs : Selections placed.frame) (v : Result placed) (d : o.bundle.Data)
    (x : Point placed.frame .store) (sent : ValueFields F128) : Prop :=
  let p := selected base route xs
  let suffix := memoryMoves base.program placed
  let prices := native_staged_prices base rows p rfl access
  letI : Choreo.HasUniformChallenges suffix.spec := ⟨suffix.uniform⟩
  AtLiveMemory p occ v d (StoreOpening placed d x sent)
    (withoutInteger p.source p.absent access) (q := suffix.spec) prices.1 (price rows)

set_option maxHeartbeats 1000000 in
/-- Bind the selected key batch, crossing vector and unread memory script.
Failure of the pending split rejects. The common price includes the vector
once even for two registrations or an idle reservation.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem checked_live_cycles (base : Native o placed) (rows : List (ℕ × Ledger.Epoch1.Node))
    (occ : occupiedFamilies (portGeometry placed.frame) ≠ [])
    (route : Family → ℕ → ℕ) (access : Openings.ColumnAccess view)
    (xs : Selections placed.frame) (v : Result placed) (d : o.bundle.Data)
    (x : Point placed.frame .store) (sent : ValueFields F128)
    (next : LiveSuffix base rows occ route access xs v d x sent) :
    letI : Choreo.HasUniformChallenges (tail base).spec := ⟨(tail base).uniform⟩
    Checked (continuation base rows occ route access xs v) d
      ((v, d) ∈ Router.Slots.Virtual.outputLanguage base.source.routing
        (register (noM (oracles := o) placed base.absent)
          (Placed.fixed placed base.program route) xs).gathers (exitOf placed) ∧
        StoreOpening placed d x sent)
      (fun _ _ => True) (tailPrice base rows) := by
  let p := selected base route xs
  let suffix := memoryMoves base.program placed
  let _ : Choreo.HasUniformChallenges suffix.spec := ⟨suffix.uniform⟩
  let _ : Choreo.HasUniformChallenges (tail base).spec := ⟨(tail base).uniform⟩
  have prices := native_staged_prices base rows p rfl access
  have keys := selected_keys (oracles := o) placed base.program base.configuration
    base.scope base.absent route xs
  exact live_step p occ v d (StoreOpening placed d x sent)
    (withoutInteger p.source p.absent access) (q := suffix.spec) (schedule := (tail base).spec)
    prices.1 (prices.2.1 (statement p occ v)) (nodeError (phaseLoss base.cycleProjection.linkGroups))
    (price rows) (tailPrice base rows) prices.2.2.2 keys.1 keys.2 next

private theorem at_slot_return {B : OracleBundle} {V : Type} {e : VirtualOperands.ExitShape}
    (slots : Five → Script B B V (Router.Slots.Virtual.batchProtocolSpec e))
    (joint : Script B B (Five × V) (FinalGather.groupedSpec e))
    (d : B.Data) (fields count need : Five → V → Prop) (goal : Five → V → B.Data → Prop)
    (facts : ∀ z (t : OracleTranscript (Unread e)),
      let run := (slots z).eval d ⟨lanes z, t⟩
      joint.eval d ⟨z, t⟩ = (run.1, (z, run.2.1), run.2.2) ∧
      run.2.2 = d ∧ fields z run.2.1 ∧ count z run.2.1)
    (step : ∀ z v, need z v → goal z v d)
    (z : Five) (t : OracleTranscript (Unread e)) :
    let run := (slots z).eval d ⟨lanes z, t⟩
    let v := run.2.1
    (run.2.2 = d → fields z v → count z v → need z v) → goal z v run.2.2 := by
  intro run v next
  have eq := (facts z t).2
  rw [eq.1]
  exact step z v (next eq.1 eq.2.1 eq.2.2)

set_option maxHeartbeats 800000 in
/-- Specialize at the actual virtual return, with the closing triple selecting
the registrations and the remaining two coordinates selecting the lanes.
Both store-only and load-then-store histories keep the original opening.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
theorem checked_store_cycles (base : Native o placed) (rows : List (ℕ × Ledger.Epoch1.Node))
    (route : Family → ℕ → ℕ) (history : History placed.frame .store)
    (access : Openings.ColumnAccess view) (d : o.bundle.Data)
    (outerTr : OracleTranscript (outerSpec a.logT))
    (x : Point placed.frame .store) (msg : Message .store) (sent : ValueFields F128)
    (ok : decode .store msg = some sent)
    (z : Five) (t : OracleTranscript (Unread (exitOf placed))) :
    let u := decoded base route history d outerTr x msg sent ok
    let last := u.sample (triple z)
    let run := (u.slots last).eval d ⟨lanes z, t⟩
    let v := run.2.1
    let xs := u.selections (triple z)
    (run.2.2 = d → v.claims.laneCoefficients = lanes z → v.count = (u.gathers last).length →
      LiveSuffix base rows (occupied history) route access xs v d x sent) →
    letI : Choreo.HasUniformChallenges (tail base).spec := ⟨(tail base).uniform⟩
    Checked (continuation base rows (occupied history) route access xs v) run.2.2
      ((v, run.2.2) ∈ Router.Slots.Virtual.outputLanguage u.routing (u.gathers last) (exitOf placed) ∧
        StoreOpening placed d x sent)
      (fun _ _ => True) (tailPrice base rows) := by
  intro u
  let _ : Choreo.HasUniformChallenges (tail base).spec := ⟨(tail base).uniform⟩
  with_reducible
    refine at_slot_return (B := o.bundle) (e := exitOf placed) (V := Result placed)
      (fun w => u.slots (u.sample (triple w))) u.grouped d
      (fun w v => v.claims.laneCoefficients = lanes w)
      (fun w v => v.count = (u.gathers (u.sample (triple w))).length)
      (fun w v => LiveSuffix base rows (occupied history) route access (u.selections (triple w)) v d x sent)
      (fun w v data =>
        Checked (continuation base rows (occupied history) route access (u.selections (triple w)) v) data
          ((v, data) ∈ Router.Slots.Virtual.outputLanguage u.routing
            (u.gathers (u.sample (triple w))) (exitOf placed) ∧ StoreOpening placed d x sent)
          (fun _ _ => True) (tailPrice base rows)) (u.slot_eval d) ?_ z t
  intro w v
  exact checked_live_cycles base rows (occupied history) route access (u.selections (triple w)) v d x sent

end ActualGather.NoM

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
