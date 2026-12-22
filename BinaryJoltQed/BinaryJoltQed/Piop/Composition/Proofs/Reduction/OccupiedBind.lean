import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ChosenKeys
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RecoverOutput
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ReverseJoin
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.VectorPrice

/-!
# The checked cycle continuation for occupied crossings without M

The reference program fixes the schedule and cycle rows before selection.
Each selected plan uses the original slot return and passes its own evaluated
cycle result to memory. The unread batches still have to protect the weighted
claims and the slot port fields at their own prices.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction OracleComp PFunctor FreeM Verifier Verifier.Transcript
open Router.Cycles Integer.Bridge Ledger Ledger.Epoch1
open scoped ENNReal
open Memory.Bytecode.HostComposition (errors)
open Router.Slots (Checked Errors)
open Router.Slots.Virtual (VirtualOutput ConfiguredOutput honestPortFields)
open Reduce.Cycles (TableView)
open Reduce.Ports (occupiedFamilies)
open BinaryDraws (price)
open private paired from BinaryJoltQed.Piop.Composition.Proofs.Reduction.RegisteredCharges
open private Native.crossing_shape from BinaryJoltQed.Piop.Composition.Proofs.Reduction.NativeJoin
open private Native.reported_folds from BinaryJoltQed.Piop.Composition.Proofs.Reduction.ReverseJoin
open private virtual_type from BinaryJoltQed.Piop.Composition.Proofs.Reduction.EvaluatedSlot
open private cycleMoves memoryMoves from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

variable {a : Admitted} {o : ConfiguredOracles a} {view : TableView a o.bundle}
    {placed : Placement view}

/-- A reservation contributes a trace and a RAM gather even with no live rows. -/
private theorem occupied_gathers (p : Native o placed)
    (occupied : occupiedFamilies (portGeometry placed.frame) ≠ []) :
    p.host.registered.gathers ≠ [] := by
  have order : (p.load.toList ++ p.store.toList).map (·.family) =
      occupiedFamilies (portGeometry placed.frame) := p.layout.1
  have pairs : p.host.registered.gathers =
      (p.load.toList ++ p.store.toList).flatMap fun c => [c.gather, c.ram] :=
    paired a.logT p.load p.store p.loadKind p.storeKind
  rw [pairs]
  cases entries : p.load.toList ++ p.store.toList with
  | nil =>
    rw [entries] at order
    exact (occupied order.symm).elim
  | cons c cs =>
    change c.gather :: c.ram :: _ ≠ []
    exact fun h => by cases h

/-- The five reported sums concern the linked statement. The binding projects
that very statement back to the native part of the slot return. -/
private theorem linked_folds (p : Native o placed) {exit : VirtualOperands.ExitShape}
    (v : VirtualOutput ⟨a.logT⟩ exit) (data : o.bundle.Data) (stmt : p.host.Statement)
    (linked : LinkedStatement p.host.Statement p.host.phase) (same : linked.statement = stmt)
    (slot : Join.slotOutput p.host.registered.gathers (p.host.slots stmt) = v.toOutput)
    (native : (linked, data) ∈ p.host.native.batch.toMemberBatch.inputLanguage) :
    (v.toOutput, data) ∈ Router.Slots.outputLanguage p.source.routing := by
  have folds := Native.reported_folds p linked data native
  rw [same] at folds
  change Join.slotOutput (domain := ⟨a.logT⟩) (exit := p.host.exit)
    p.registered.gathers stmt = v.toOutput at slot
  rw [slot] at folds
  exact folds

/-- Specialize the advice guard before expanding the concrete registration
and its dependent cycle opening. -/
private theorem no_integer_step {host : JoinHost a o} (source : CycleSource host placed)
    (absent : host.registered.integer = none) (binding : SlotBinding host)
    {exit : VirtualOperands.ExitShape} (same : host.exit = exit)
    (nonempty : host.registered.gathers ≠ [])
    (fits : ∀ g ∈ host.registered.gathers, g.Fits exit)
    (pack : VirtualOutput ⟨a.logT⟩ exit =
      ConfiguredOutput ⟨a.logT⟩ host.exit host.registered.gathers)
    (v : VirtualOutput ⟨a.logT⟩ exit) (data : o.bundle.Data)
    (rest : CycleResult host source.links placed → Batches o.bundle)
    {q tail : OracleProtocolSpec} [Choreo.HasUniformChallenges q] [Choreo.HasUniformChallenges tail]
    (runs : ∀ y, (rest y).Follows q)
    (h : (source.staged (binding.statement (cast pack v)) rest).Follows tail)
    (linkError : ℝ≥0∞) (later : Errors q) (cost : Errors tail)
    (prices : ∀ e : tail = FreeM.append source.checkedSpec (fun _ => q),
      (e ▸ cost : Errors (FreeM.append source.checkedSpec fun _ => q)) =
        errors (cycleWeightError source linkError) later)
    (terminal : (source.checkedBatch.batch.withHosted a none).TerminalAgrees)
    (links : LinkPhaseSound linkError host.phase source.checkedBatch.toNativeConfiguration none) :
    let stmt := binding.statement (cast pack v)
    let ports := v.port = honestPortFields a.logT host.registered.gathers exit
      v.alpha v.prefixPoint data
    let target := (v, data) ∈ Router.Slots.Virtual.outputLanguage source.routing
      host.registered.gathers exit
    (∀ linked : LinkedStatement host.Statement host.phase, linked.statement = stmt →
      host.native.view stmt = Join.cycleInput a v.toOutput →
      Join.slotOutput host.registered.gathers (host.slots stmt) = v.toOutput →
      (linked, data) ∈ host.native.batch.toMemberBatch.inputLanguage →
      (v.toOutput, data) ∈ Router.Slots.outputLanguage source.routing) →
    (∀ tr : OracleTranscript source.checkedSpec,
      let r := (source.run stmt).eval data tr
      let y := r.2.1
      (∀ chk ∈ r.1, chk.holds = true) → r.2.2 = data →
      host.otherCounts y.after.output y.after.outcome = host.advice y.after.output →
      (host.crossingPrefix y.after).map (fun entry => (entry.ram, entry.alpha)) =
        host.registered.ram.map (fun g => (g, host.scalarAlpha y.after.output.linked.statement)) →
      Checked ((rest y).run q (runs y)) data
        (WeightPost source y data ∧ ports) (fun _ _ => True) later) →
    Checked ((source.staged stmt rest).run tail h) data target (fun _ _ => True) cost := by
  intro stmt ports target folds next
  refine staged_weight_bind_recovered source binding same nonempty fits pack v data rest
    runs h linkError later cost prices terminal links folds ?_
  intro tr r y passed kept coverage
  exact next tr passed kept (coverage absent)

set_option maxHeartbeats 800000 in
/-- The occupied branch of the evaluated slot bind. The base supplies the
program and placement for all selections. Only passing checked cycles require
a certificate for the remaining memory, bytecode, port and opening batches.
The trace weights use the sampled betas while the RAM prefix retains alpha.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::Straddles::bind` -/
theorem occupied_bind (base : Native o placed) (rows : List (ℕ × Ledger.Epoch1.Node))
    (occupied : occupiedFamilies (portGeometry placed.frame) ≠ [])
    (route : Straddle.Family → ℕ → ℕ) (samples : Selections placed.frame)
    (access : Openings.ColumnAccess view)
    (v : VirtualOutput ⟨a.logT⟩ (families placed.frame).exitShape) (data : o.bundle.Data) :
    let src := Placed.fixed placed base.program route
    let first := noM (oracles := o) placed base.absent
    let p : Native o placed :=
      { program := base.program
        configuration := base.configuration
        scope := base.scope
        absent := base.absent
        load := samples.load.entry src
        store := samples.store.entry src
        loadKind := samples.load.kind src
        storeKind := samples.store.kind src
        layout := layout first src samples }
    let same : p.host.exit = (families placed.frame).exitShape :=
      congrArg Join.Families.exitShape p.families
    let pack := virtual_type (domain := ⟨a.logT⟩) same (occupied_gathers p occupied)
    let stmt := p.binding.statement (cast pack v)
    let rest := withoutInteger p.source p.absent access
    let suffix := memoryMoves base.program placed
    let tail := (cycleMoves a.logT (families placed.frame)).followedBy suffix
    let prices := native_staged_prices base rows p rfl access
    let ports := v.port = honestPortFields a.logT p.host.registered.gathers
      (families placed.frame).exitShape v.alpha v.prefixPoint data
    (∀ tr : OracleTranscript p.source.checkedSpec,
      let r := (p.source.run stmt).eval data tr
      let y := r.2.1
      (∀ chk ∈ r.1, chk.holds = true) → r.2.2 = data →
      p.host.otherCounts y.after.output y.after.outcome = p.host.advice y.after.output →
      (p.host.crossingPrefix y.after).map (fun entry => (entry.ram, entry.alpha)) =
        p.host.registered.ram.map (fun g => (g, p.host.scalarAlpha y.after.output.linked.statement)) →
      letI : Choreo.HasUniformChallenges suffix.spec := ⟨suffix.uniform⟩
      Checked ((rest y).run suffix.spec (prices.1 y)) data
        (WeightPost p.source y data ∧ ports) (fun _ _ => True) (price rows)) →
    letI : Choreo.HasUniformChallenges tail.spec := ⟨tail.uniform⟩
    Checked ((p.source.staged stmt rest).run tail.spec (prices.2.1 stmt)) data
      ((v, data) ∈ Router.Slots.Virtual.outputLanguage p.source.routing
        p.host.registered.gathers (families placed.frame).exitShape)
      (fun _ _ => True) (price (cycleRows (checkedCycleEvents base.cycleProjection) ++ rows)) := by
  intro src first p same pack stmt rest suffix tail prices ports next
  let _ : Choreo.HasUniformChallenges suffix.spec := ⟨suffix.uniform⟩
  let _ : Choreo.HasUniformChallenges tail.spec := ⟨tail.uniform⟩
  have fits : ∀ g ∈ p.host.registered.gathers, g.Fits (families placed.frame).exitShape := by
    rw [← same]
    exact (Native.crossing_shape a.logT p.load p.store p.loadKind p.storeKind).2.2.2
  have keys := selected_keys (oracles := o) placed base.program base.configuration
    base.scope base.absent route samples
  refine no_integer_step p.source rfl p.binding same (occupied_gathers p occupied)
    fits pack v data rest
    (q := suffix.spec) (tail := tail.spec) prices.1 (prices.2.1 stmt)
    (nodeError (phaseLoss base.cycleProjection.linkGroups)) (price rows)
    (price (cycleRows (checkedCycleEvents base.cycleProjection) ++ rows))
    prices.2.2.2 keys.1 keys.2 ?_ next
  intro linked eq _ slot native
  exact linked_folds p v data stmt linked eq slot native

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
