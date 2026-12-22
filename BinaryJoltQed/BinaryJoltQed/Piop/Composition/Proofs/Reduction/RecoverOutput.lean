import BinaryJoltQed.Piop.Composition.Proofs.Reduction.BatchResult
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PhysicalWeights
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.StagedBind

/-!
# Configured output recovery before the crossing draw

The physical sums recover the key weights and the last block of the joined
opening on the evaluated datum. The earlier providers, shared cells and
pending targets come from the retained claims at that same output.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open scoped ENNReal
open Interactive Interaction OracleComp PFunctor FreeM Verifier Verifier.Transcript
open Router.Slots (Checked Errors)
open Router.Slots.Virtual (VirtualOutput ConfiguredOutput honestPortFields)
open Router.Cycles Integer.Bridge
open Memory.Bytecode.HostComposition (errors)

variable {a : Admitted} {oracles : ConfiguredOracles a}
    {view : Reduce.Cycles.TableView a oracles.bundle} {p : Placement view}
    {host : JoinHost a oracles}

/-- The evaluated batch fixes both copies of the linked statement and point.
Recovery uses the separate equations before sampling, independently of whether
the batch checks passed. -/
theorem recovers_configured (source : CycleSource host p) (stmt : host.Statement)
    (data : oracles.bundle.Data) : RecoversConfigured source stmt data := by
  intro tr _ result r claims
  obtain ⟨keep, separate⟩ := claims
  obtain ⟨base, prior, cells, pending, route, decode⟩ := keep
  let out := (keyBatch host source.links).joinOutput r
  obtain ⟨weights, suffix⟩ :=
    (CrossingWeight.separate_iff source r result.2 route decode).mp separate
  have joined := (CrossingWeight.joined_values_iff out result.2).mpr ⟨prior, suffix⟩
  exact (source.runWith_output_iff stmt data tr).mpr ⟨base, joined, cells, weights, pending⟩

/-- Bind the evaluated slot return through the checked batch and the crossing
draw. The passing continuation still protects the combined equations at the
actual scales, the retained claims and the slot fields on the unread tail.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem staged_weight_bind_recovered (source : CycleSource host p) (binding : SlotBinding host)
    {exit : VirtualOperands.ExitShape} (same : host.exit = exit)
    (nonempty : host.registered.gathers ≠ [])
    (fits : ∀ g ∈ host.registered.gathers, g.Fits exit)
    (pack : VirtualOutput ⟨a.logT⟩ exit =
      ConfiguredOutput ⟨a.logT⟩ host.exit host.registered.gathers)
    (v : VirtualOutput ⟨a.logT⟩ exit) (data : oracles.bundle.Data)
    (rest : CycleResult host source.links p → Batches oracles.bundle)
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
      (host.registered.integer = none →
        host.otherCounts y.after.output y.after.outcome = host.advice y.after.output) →
      (host.crossingPrefix y.after).map (fun entry => (entry.ram, entry.alpha)) =
        host.registered.ram.map (fun g => (g, host.scalarAlpha y.after.output.linked.statement)) →
      Checked ((rest y).run q (runs y)) data
        (WeightPost source y data ∧ ports) (fun _ _ => True) later) →
    Checked ((source.staged stmt rest).run tail h) data target (fun _ _ => True) cost := by
  intro stmt ports target
  exact staged_weight_bind_checked source binding same nonempty fits pack v data rest
    runs h linkError later cost prices terminal links (recovers_configured source stmt data)

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
