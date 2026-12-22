import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Flow
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CheckedOuter
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.EvaluatedSlot
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.WeightBinding
import BinaryJoltQed.Piop.Router.Cycles.Proofs.Configured

/-!
# Checked cycles and the crossing draw at a slot return

The configured batch ends before the crossing coefficients are sampled.
At its evaluated output, the unchanged claims and two physical sums must
suffice to recover the configured claims. The remainder protects the unchanged
claims and just the combined equation at each actual coefficient.

* `cycle_weight_checked` includes the vector price from `CrossingWeight.after_price`.
* `staged_weight_bind_checked` runs the continuation on the unread transcript,
  retaining the slot fields and the checks of the selected cycle batch.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open scoped ENNReal
open Interactive Interaction OracleComp PFunctor FreeM Verifier Verifier.Transcript
open Router.Slots (Checked Errors)
open Router.Slots.Virtual (VirtualOutput ConfiguredOutput honestPortFields)
open Router.Cycles Integer.Bridge Integer.Bridge.AdapterProofs
open CrossingWeight (Separate Combined after_checked after_facts after_error)
open Memory.Bytecode.HostComposition (errors)
open private Router.Slots.Checked.treeOf Router.Slots.Checked.rejected from
  BinaryJoltQed.Piop.Router.Slots.Proofs.GatherSoundness
open private run_applyBatch from BinaryJoltQed.Piop.Composition.Proofs.Carry
open private same_schedule from BinaryJoltQed.Piop.Composition.Proofs.Reduction.OuterCycles
open private batch_data cycle_data from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.CheckedOuter
open private checked_cycles virtual_projection from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.EvaluatedSlot
open private Integer.Bridge.JoinHost.runWith_sound Integer.Bridge.JoinHost.Ensures
  Integer.Bridge.JoinHost.bind_ensures Integer.Bridge.JoinHost.afterBatch_result from
  BinaryJoltQed.Piop.Integer.Bridge.Proofs.Statements.Join
open private forall_append from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Adapter

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

/-- Transporting a schedule can change the chosen uniform sampler. Its event
probabilities at each node are independent of that choice. -/
private theorem uniform_tree {p : OracleProtocolSpec} {u v : Choreo.HasUniformChallenges p}
    {state : Prop} {accept : OracleTranscript p → Prop} {err : Errors p}
    (cert : Nonempty (RBRSoundnessTree oracleRoles p state accept
      ⟨@Choreo.uniformDraw p u⟩ err)) :
    Nonempty (RBRSoundnessTree oracleRoles p state accept ⟨@Choreo.uniformDraw p v⟩ err) := by
  obtain ⟨tree⟩ := cert
  have sound : @Memory.Bytecode.HostComposition.SoundAt p u err state accept :=
    RBRSoundnessTree.toRbrSoundnessUsing oracleRoles _ _ _ _ fun _ hn =>
      tree.weaken (fun _ => hn) (fun _ h => h)
  have changed : @Memory.Bytecode.HostComposition.SoundAt p v err state accept :=
    Batches.changeSampler sound (fun _ => le_rfl)
  obtain ⟨F, bound⟩ := changed
  have result := Router.Slots.Checked.treeOf () F.extendToLanguage
    (StateFunction.BoundedAt.extendToLanguage bound ())
  exact ⟨result.weaken (fun hn h => hn (F.extendToLanguage.emptyTranscript () h))
    (fun _ h => h)⟩

/-- The schedule selected by the builder and the common continuation schedule
agree along a transcript. With no transcript the accepting event is empty. -/
private theorem checked_step {B : OracleBundle} {X : Type} {p q schedule : OracleProtocolSpec}
    [up : Choreo.HasUniformChallenges p] [uq : Choreo.HasUniformChallenges q]
    [uniform : Choreo.HasUniformChallenges schedule]
    (batch : Script B B X p) (phases : PhaseMap p) (rest : X → Batches B)
    (runs : ∀ x, (rest x).Follows q)
    (h : (Batches.step batch phases rest).Follows schedule)
    (data : B.Data) {state : Prop} {mid : X → B.Data → Prop}
    {err : Errors p} (later : Errors q) (cost : Errors schedule)
    (prices : ∀ e : schedule = FreeM.append p (fun _ => q),
      (e ▸ cost : Errors (FreeM.append p fun _ => q)) = errors err later)
    (first : Checked batch data state mid err)
    (next : ∀ tr : OracleTranscript p, let r := batch.eval data tr
      (∀ chk ∈ r.1, chk.holds = true) →
      Checked ((rest r.2.1).run q (runs r.2.1)) r.2.2 (mid r.2.1 r.2.2)
        (fun _ _ => True) later) :
    Checked ((Batches.step batch phases rest).run schedule h) data state
      (fun _ _ => True) cost := by
  have bound := Router.Slots.Checked.bind_evaluated
    (k := fun x => (rest x).run q (runs x)) (cost := later)
    (post := fun _ _ => True) first next
  by_cases available : Nonempty (OracleTranscript schedule)
  · obtain ⟨tr⟩ := available
    have eq : schedule = FreeM.append p (fun _ => q) :=
      same_schedule (Batches.step batch phases rest) (t := FreeM.append p fun _ => q)
        h ⟨q, rfl, runs⟩ data tr
    subst schedule
    have bind : (Batches.step batch phases rest).run _ h =
        batch.bind (fun x => (rest x).run q (runs x)) :=
      run_applyBatch (fun _ : Unit => batch) id phases (fun _ : Unit => rest)
        (fun _ => runs) (fun _ => h) () tr
    have price : cost = errors err later := prices rfl
    rw [bind, price]
    exact uniform_tree (u := @Choreo.HasUniformChallenges.append p (fun _ => q) up
      (fun _ => uq)) (v := uniform) bound
  · exact ⟨Router.Slots.Checked.rejected fun tr _ => available ⟨tr⟩⟩

variable {a : Admitted} {oracles : ConfiguredOracles a}
    {view : Reduce.Cycles.TableView a oracles.bundle} {p : Placement view}
    {host : JoinHost a oracles}

/-- Both key batch variants project the native points and link data. -/
private theorem checked_contract (source : CycleSource host p) :
    source.checkedBatch.toNativeConfiguration.OutputContract := by
  unfold CycleSource.checkedBatch keyBatch
  cases host.registered.joins <;> intro linked point opening <;>
    exact source.contract linked point opening.1.1

/-- With links, specialize the universal input at one honest target vector.
No assertion about the sampled link targets follows from this projection. -/
private theorem core_member {phase : Option LinkPhase} {S : Type}
    (native : NativeConfiguration a oracles S phase) (stmt : S) (data : oracles.bundle.Data)
    (input : (stmt, data) ∈ configuredInputLanguage phase native none) :
    ∃ linked : LinkedStatement S phase, linked.statement = stmt ∧
      (linked, data) ∈ configuredCoreInputLanguage native none := by
  cases phase with
  | none => exact ⟨stmt, rfl, input⟩
  | some phase =>
    let draws : Fin phase.draws → F128 := fun _ => 0
    exact ⟨LinkedInput.mk stmt draws (native.linkClaimsAt stmt draws data), rfl, input.2 draws⟩

/-- Drop the key and port members, retaining the joined sum when it was batched. -/
private theorem checked_members (source : CycleSource host p)
    (stmt : host.Statement) (data : oracles.bundle.Data)
    (input : (stmt, data) ∈ configuredInputLanguage host.phase
      source.checkedBatch.toNativeConfiguration none) :
    ∃ linked : LinkedStatement host.Statement host.phase, linked.statement = stmt ∧
      (linked, data) ∈ host.native.batch.toMemberBatch.inputLanguage ∧
      (host.registered.joins = true → Join.claimValue (host.joined stmt) =
        Hosted.cubeSum (Join.joinSummand a.logT (host.joined stmt) data)) := by
  obtain ⟨linked, same, members, _⟩ := core_member source.checkedBatch.toNativeConfiguration
    stmt data input
  let P (value : F128) (member : CycleMember a oracles.bundle) :=
    ((value, FixedCycleCoordinates.initial a), data) ∈ member.toSummand.language ![0, 1] a.logT
  have dropKeys (batch : NativeBatch a oracles host.Statement host.phase)
      (all : (linked, data) ∈ (attachKeyLinks batch source.links).inputLanguage) :
      (linked, data) ∈ batch.inputLanguage :=
    ((forall_append P (batch.claim linked) (source.links.claim linked)
      (batch.member linked) (source.links.member linked)).mp all).1
  have dropPorts (pair : (linked, data) ∈ host.portPair.inputLanguage) :
      (linked, data) ∈ host.native.batch.toMemberBatch.inputLanguage :=
    ((forall_append P (host.native.batch.claim linked) (host.portLinks.claim linked)
      (host.native.batch.member linked) (host.portLinks.member linked)).mp pair).1
  refine ⟨linked, same, ?_⟩
  change (linked, data) ∈ (keyBatch host source.links).batch.inputLanguage at members
  unfold keyBatch at members
  split at members
  · obtain ⟨pair, joint⟩ := (host.gatherBatch_inputLanguage_iff linked data).mp
      (dropKeys host.gatherBatch members)
    rw [same] at joint
    exact ⟨dropPorts pair, fun _ => joint⟩
  · rename_i absent
    exact ⟨dropPorts ((host.portBatch_inputLanguage_iff linked data).mp
      (dropKeys host.portBatch members)), fun present => (absent present).elim⟩

/-- If the batch omitted the join, the successful split has no parts. -/
private theorem split_sum (host : JoinHost a oracles)
    (joined : Join.Joined oracles.bundle a.logT) (data : oracles.bundle.Data)
    (providers : joined.map Prod.fst = host.registered.joinProviders)
    (batched : host.registered.joins = true → Join.claimValue joined =
      Hosted.cubeSum (Join.joinSummand a.logT joined data)) :
    Join.claimValue joined = Hosted.cubeSum (Join.joinSummand a.logT joined data) := by
  by_cases present : host.registered.joins = true
  · exact batched present
  unfold Join.Registered.joins at present
  rw [← providers] at present
  cases joined with
  | nil => simp [Join.claimValue, Join.joinSummand, Join.joinTerms, Hosted.cubeSum]
  | cons => exact (present rfl).elim

set_option maxHeartbeats 800000 in
/-- The final coverage check is available to the continuation even though the
cycle soundness bound only needs the configured output and pending links. -/
private theorem cycle_coverage (source : CycleSource host p) (stmt : host.Statement)
    (data : oracles.bundle.Data) :
    Integer.Bridge.JoinHost.Ensures (source.run stmt) data fun cycle _ =>
      host.registered.integer = none →
        host.otherCounts cycle.after.output cycle.after.outcome = host.advice cycle.after.output := by
  unfold CycleSource.run
  refine Integer.Bridge.JoinHost.bind_ensures (first := host.runWith source.checkedBatch stmt)
    (batch_data (host := host) source.checkedBatch stmt data) ?_
  intro checked tr
  obtain ⟨t, ⟨⟩, rfl⟩ : ∃ u v, Generic.Transcript.append host.afterBatchSpec
      (fun _ => OracleProtocolSpec.done) u v = tr :=
    ⟨_, _, Generic.Transcript.append_split _ _ tr⟩
  erw [Choreo.eval_bind]
  intro ok
  let out := (keyBatch host source.links).toBatch.result checked
  obtain ⟨same, _, coverage⟩ := Integer.Bridge.JoinHost.afterBatch_result host out data t
    (fun chk hc => ok chk (List.mem_append_left _ hc))
  rw [same] at coverage
  exact coverage

section Weights

variable (source : CycleSource host p)

/-- The route must agree with the committed pointers for every registered
family. The layout fixes their live counts but leaves the pointers free. -/
def Route (data : oracles.bundle.Data) : Prop :=
  ∀ c ∈ host.registered.crossings, ∀ i < c.table.live,
    c.table.pointer i = ((source.tables data c.family).table.row i).cycle

open Reduce.Ports Reduce.Ports.Epoch1 in
/-- The physical ranks represent the same decoded rows used by the key links.
This is an obligation on the datum, including unused ranks of a reservation. -/
def Decode (data : oracles.bundle.Data) : Prop :=
  ∀ f ∈ occupiedFamilies (portGeometry p.frame),
    RanksDecode (.ofPlaced p.frame) f (placedRows p.frame (p.bit data) f)
      (source.tables data f).table.row

/-- The opening claims unaffected by the crossing draw, together with the
routing and decoding obligations needed to interpret the two physical sums.
Only the earlier providers survive in the joined block. The shared key cells
exclude its weight vector. Pending uses the reported targets at the same slot. -/
def Keep (r : (keyBatch host source.links).batch.Out) (data : oracles.bundle.Data) : Prop :=
  let k := keyBatch host source.links
  let out := k.joinOutput r
  let reg := host.registered
  let off := ((reg.integer.toList ++ reg.products ++ reg.bigint.toList).map
    Join.Provider.outputCount).sum
  let slot := host.native.batch.outputSlotPoint (host.nativeOut out)
  (out, data) ∈ host.openingClaims ∧
    (reg.joins = true → (List.ofFn out.values).take off =
      (reg.honestOutputs data (host.bitPoint out) (host.cyclePoint out)).take off) ∧
    (k.crossing r).cells = (source.links.openingAt out.linked out.point data).cells ∧
    source.pending slot out.linked.links data ∧ Route source data ∧ Decode source data

/-- The representation step is needed only at an evaluated, passing checked
batch, before any crossing draw. This is where alignment of the two copies
of the link data and point, and the two physical sum identities, are used. -/
def RecoversConfigured (stmt : host.Statement) (data : oracles.bundle.Data) : Prop :=
  ∀ tr : OracleTranscript (host.runSpec source.checkedBatch),
    (∀ chk ∈ ((host.runWith source.checkedBatch stmt).eval data tr).1, chk.holds = true) →
    let result := ((host.runWith source.checkedBatch stmt).eval data tr).2
    let r := (keyBatch host source.links).batch.nativeOut a none result.1
    Keep source r result.2 ∧ Separate source r result.2 →
      result ∈ configuredOutputLanguage source.checkedBatch.toNativeConfiguration none

/-- The weight component is precisely the one consumed by
`CrossingWeight.combined_iff_members`, including at a zero coefficient. -/
def WeightPost (cycle : CycleResult host source.links p) (data : oracles.bundle.Data) : Prop :=
  Keep source cycle.result data ∧ Combined source cycle.result data cycle.after.betas

/-- One configured batch, the crossing vector, then the identity return. -/
def cycleWeightError (linkError : ℝ≥0∞) : Errors source.checkedSpec :=
  errors (host.runRoundError linkError source.checkedBatch)
    (errors (q := OracleProtocolSpec.done) (after_error host) (fun _ => 0))

/-- The crossing part adds one node for any positive reservation count,
including two families and reservations with no live ranks. -/
theorem cycle_weight_price (linkError : ℝ≥0∞) (path : Path source.checkedSpec) :
    let batch := (Path.split (host.runSpec source.checkedBatch)
      (fun _ => FreeM.append host.afterBatchSpec fun _ => OracleProtocolSpec.done) path).1
    (∑ c ∈ challengeNodesOn oracleRoles _ path, cycleWeightError source linkError c) =
      (∑ c ∈ challengeNodesOn oracleRoles _ batch, host.runRoundError linkError source.checkedBatch c) +
        (if host.families.crossingCount = 0 then 0 else Ledger.nodeError 1) := by
  intro batch
  unfold cycleWeightError errors
  erw [sum_challengeNodesOn_combineDraw]
  refine congrArg₂ (fun x y : ℝ≥0∞ => x + y) rfl ?_
  rw [sum_challengeNodesOn_combineDraw, Finset.sum_const_zero, add_zero, CrossingWeight.after_price]

end Weights

set_option maxHeartbeats 1000000 in
/-- Bind the checked terminal to the actual crossing vector. Passing checks
give the output, datum, coverage and RAM order independently of the weight
claims. Only the pre-draw representation step uses both individual sums.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem cycle_weight_checked (source : CycleSource host p) (stmt : host.Statement)
    (data : oracles.bundle.Data) (linkError : ℝ≥0∞)
    (terminal : (source.checkedBatch.batch.withHosted a none).TerminalAgrees)
    (links : LinkPhaseSound linkError host.phase source.checkedBatch.toNativeConfiguration none)
    (recover : RecoversConfigured source stmt data) :
    Checked (source.run stmt) data
      ((stmt, data) ∈ configuredInputLanguage host.phase source.checkedBatch.toNativeConfiguration none)
      (WeightPost source) (cycleWeightError source linkError) := by
  have sound := Integer.Bridge.JoinHost.runWith_sound host source.checkedBatch linkError
    (configured_round_by_round_sound a oracles host.Statement host.phase
      source.checkedBatch.toNativeConfiguration none linkError terminal
      (checked_contract source) links)
  let claims := configuredOutputLanguage source.checkedBatch.toNativeConfiguration none
  have batch : Checked (host.runWith source.checkedBatch stmt) data
      ((stmt, data) ∈ configuredInputLanguage host.phase source.checkedBatch.toNativeConfiguration none)
      (fun y d => (y, d) ∈ claims) (host.runRoundError linkError source.checkedBatch) :=
    Router.Slots.Checked.of_sound sound id (fun _ h => h)
  unfold CycleSource.run
  refine Router.Slots.Checked.bind_evaluated
    (q := FreeM.append host.afterBatchSpec fun _ => OracleProtocolSpec.done)
    (cost := errors (q := OracleProtocolSpec.done) (after_error host) (fun _ => 0)) batch ?_
  intro tr ok
  let result := ((host.runWith source.checkedBatch stmt).eval data tr).2
  let r := (keyBatch host source.links).batch.nativeOut a none result.1
  let out := (keyBatch host source.links).toBatch.result result.1
  let keep := Keep source r result.2
  refine Router.Slots.Checked.weaken (state := keep ∧ Separate source r result.2)
    (post := WeightPost source) ?_ (recover tr ok) (fun _ _ h => h)
  refine Router.Slots.Checked.bind_evaluated (q := OracleProtocolSpec.done)
    (cost := fun _ => 0) (after_checked source r result.2 keep) ?_
  intro u passed
  let post := ((host.afterBatch out).eval result.2 u).2
  obtain ⟨same, datum, coverage, ram⟩ := after_facts out result.2 u passed
  refine ⟨.done fun hn accepted => hn ?_⟩
  have valid : Keep source r post.2 ∧ Combined source r post.2 post.1.betas := accepted.2
  have preserved : post.2 = result.2 := datum
  rw [preserved] at valid
  exact ⟨valid.1, valid.2, same, preserved, coverage, ram⟩

/-- Carry a fixed obligation through a batch without charging its draws twice. -/
private theorem carry_checked {B : OracleBundle} {X : Type} {s : OracleProtocolSpec}
    [Choreo.HasUniformChallenges s] {batch : Script B B X s} {data : B.Data}
    {state : Prop} {mid : X → B.Data → Prop} {err : Errors s}
    (first : Checked batch data state mid err) (pending : Prop) :
    Checked batch data (state ∧ pending) (fun x d => mid x d ∧ pending) err := by
  by_cases holds : pending
  · exact first.weaken (fun h => ⟨h, holds⟩) (fun _ _ h => h.1)
  · exact Router.Slots.Checked.impossible fun _ h => holds h.2

set_option maxHeartbeats 1000000 in
/-- Discharge the staged certificate at the evaluated virtual output. The
native sums must imply the reported folds. The split and the join sum then
recover the scaled residual using the port fields. Their equality is part
of the state the remainder must prove along with openings and pending links.

Only passing cycle transcripts require a continuation. Its script uses the
returned cycle result and the original oracle datum. The common price assigns
the configured bound, crossing vector and suffix once each. The RAM prefix
retains the slot coefficient independently of the trace scales.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem staged_weight_bind_checked (source : CycleSource host p) (binding : SlotBinding host)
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
    RecoversConfigured source stmt data →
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
  intro stmt ports target recover folds next
  refine checked_cycles source binding same nonempty pack v data rest cost h ?_
  intro projection _ actual providers _
  have slot : Join.slotOutput host.registered.gathers (host.slots stmt) = v.toOutput := by
    dsimp only [stmt]
    rw [binding.keeps]
    subst exit
    exact (virtual_projection host.registered.gathers nonempty pack v).1
  have first := carry_checked
    (cycle_weight_checked source stmt data linkError terminal links recover) ports
  have start : ((stmt, data) ∈ configuredInputLanguage host.phase
      source.checkedBatch.toNativeConfiguration none ∧ ports) → target := by
    rintro ⟨input, fields⟩
    obtain ⟨linked, eq, native, joint⟩ := checked_members source stmt data input
    refine ⟨folds linked eq projection slot native, ?_⟩
    have split : host.registered.ofOutput v = some (host.joined stmt) := actual
    have sum := split_sum host (host.joined stmt) data providers joint
    have residual := Join.join_claim_iff (domain := ⟨a.logT⟩) (exit := exit)
      (joined := host.joined stmt) (fun x => CharTwo.add_self_eq_zero x)
      host.registered v data split fits fields
    exact residual.mp sum
  refine checked_step (source.run stmt) source.checkedPhases rest runs h data
    (mid := fun y d => WeightPost source y d ∧ ports)
    (err := cycleWeightError source linkError)
    later cost prices (first.weaken start (fun _ _ proof => proof)) ?_
  intro tr r ok
  have kept : r.2.2 = data := cycle_data source stmt data tr
  rw [kept]
  exact next tr ok kept (cycle_coverage source stmt data tr ok)
    (host.crossingPrefix_ram r.2.1.after)

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
