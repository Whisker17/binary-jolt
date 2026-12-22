import BinaryJoltQed.Piop.Composition.Proofs.Reduction.GroupedMix
import BinaryJoltQed.Piop.Composition.Defs.Reduction.Prefix
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.SlotTransfer
import BinaryJoltQed.Piop.Router.Cycles.Proofs.Join

/-!
# From the evaluated grouped slot prefix to the checked cycle batch

Grafting requires a certificate only at returns reached with all prefix checks true.
A failed check stays in the ordered list for every typed extension. The rejection
tree has zero transition probability there, even though the schedule still contains
the suffix. No assertion about consuming the remaining bytes is needed.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Slots

open Interactive Interaction OracleComp PFunctor FreeM Sumcheck Interaction.TwoParty.Lens
open scoped ENNReal

namespace Checked

open private graft rejected from BinaryJoltQed.Piop.Router.Slots.Proofs.GatherSoundness

/-- Use the evaluated return and oracle datum, without requiring the intermediate
language to hold or the continuation to work on unreachable outputs. -/
theorem bind_evaluated {O M N : OracleBundle} {A B : Type} {p q : OracleProtocolSpec}
    [Choreo.HasUniformChallenges p] [Choreo.HasUniformChallenges q]
    {s : Choreo .oracle (.base O) M Unit Unit A p}
    {k : A → Choreo .oracle (.base M) N Unit Unit B q} {d : O.Data} {state : Prop}
    {mid : A → M.Data → Prop} {post : B → N.Data → Prop} {err : Errors p} {cost : Errors q}
    (hs : Checked s d state mid err)
    (hk : ∀ tr : OracleTranscript p, (∀ chk ∈ (s.eval d tr).1, chk.holds = true) →
      Checked (k (s.eval d tr).2.1) (s.eval d tr).2.2
        (mid (s.eval d tr).2.1 (s.eval d tr).2.2) post cost) :
    Checked (s.bind k) d state post
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p (fun _ => q) err fun _ => cost) := by
  classical
  unfold Checked
  rw [Choreo.uniformDraw_append]
  obtain ⟨tree⟩ := hs
  refine ⟨graft (Choreo.uniformDraw q) cost tree _ (fun tr => ?_)⟩
  by_cases ok : ∀ chk ∈ (s.eval d tr).1, chk.holds = true
  · refine (Classical.choice (hk tr ok)).weaken (fun hn h => hn ⟨ok, h⟩) ?_
    intro tail h
    rw [Choreo.eval_bind] at h
    exact ⟨fun chk hc => h.1 chk (List.mem_append_right _ hc), h.2⟩
  · refine rejected fun tail h => ok ?_
    rw [Choreo.eval_bind] at h
    exact fun chk hc => h.1 chk (List.mem_append_left _ hc)

end Checked

end BinaryJoltQed.Piop.Router.Slots

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open scoped ENNReal
open Interactive Interaction OracleComp PFunctor FreeM Verifier Verifier.Transcript
open Router.Slots (Checked Errors slotsNative slotsShape)
open Router.Slots.Virtual
open Router.Cycles (ConfiguredOracles)
open Integer.Bridge (JoinHost wordBits)
open VirtualOperands (ExitShape)
open private Integer.Bridge.SlotProofs.scheduled from
  BinaryJoltQed.Piop.Integer.Bridge.Proofs.SlotTransfer
open private Router.Slots.Checked.rejected from
  BinaryJoltQed.Piop.Router.Slots.Proofs.GatherSoundness

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

open Sumcheck in
private theorem prefix_data {B : OracleBundle} (native : Hosted.NativePart B slotsShape)
    (logT : ℕ) (gs : List (RoutedGather B)) (exit : ExitShape) (claims : Weights)
    (data : B.Data) (tr : OracleTranscript (prefixProtocolSpec exit)) :
    ((prefixProtocol native logT gs exit claims).eval data tr).2.2 = data := by
  let last := OracleProtocolSpec.message (Fin slotsShape.valueCount → F128) fun _ =>
    OracleProtocolSpec.done
  let tail := FreeM.append (Hosted.prefixTailProtocolSpec slotsShape wordBits) fun _ => last
  let messages := OracleProtocolSpec.message F128 fun _ =>
    OracleProtocolSpec.message (Fin exit.fieldCount → F128) fun _ => tail
  let head := Hosted.prefixHeadProtocolSpec slotsShape [jointShape] wordBits
  let body := FreeM.append head fun _ => messages
  rw [← Generic.Transcript.append_split (Batching.combineClaimsProtocolSpec Weights)
    (fun _ => body) tr]
  generalize Generic.Transcript.split _ _ tr = parts
  rcases parts with ⟨⟨w, ⟨⟩⟩, rest⟩
  rw [← Generic.Transcript.append_split head (fun _ => messages) rest]
  generalize Generic.Transcript.split _ _ rest = parts
  rcases parts with ⟨headTr, val, port, rest⟩
  rw [← Generic.Transcript.append_split (Hosted.prefixTailProtocolSpec slotsShape wordBits)
    (fun _ => last) rest]
  generalize Generic.Transcript.split _ _ rest = parts
  rcases parts with ⟨tailTr, values, ⟨⟩⟩
  obtain ⟨_, _, xs, hh⟩ := Integer.Bridge.SlotProofs.scheduled (w ⬝ᵥ claims) [] headTr
  obtain ⟨_, _, _, ht⟩ := Integer.Bridge.SlotProofs.scheduled val [] tailTr
  obtain ⟨_, h₁⟩ := hh B data (fun d => Hosted.boundedInput _
    (Hosted.prefixHeadPolynomial native (jointMembers logT gs) wordBits w d))
  obtain ⟨_, h₂⟩ := ht B data (fun d => Hosted.boundedInput _
    (Hosted.prefixTailPolynomial native [jointShape] wordBits w
      (Hosted.pointOfChallenges wordBits xs) d))
  unfold prefixProtocol
  erw [Choreo.eval_bind, Batching.eval_combineClaims]
  dsimp only [CoreDefinitions.independentGenerator]
  erw [Choreo.eval_check, Choreo.eval_bind, h₁]
  dsimp only [Choreo.withInputOracles]
  erw [Choreo.eval.eq_3, Choreo.eval.eq_3, Choreo.eval_bind, h₂]
  rfl

private theorem eval_retain {B : OracleBundle} {A X : Type} {p : OracleProtocolSpec}
    (s : Script B B A p) (out : A → X) (data : B.Data) (tr : OracleTranscript p)
    (kept : (s.eval data tr).2.2 = data) :
    (s.bind fun a => Choreo.done (out a) (OracleMap.id B)).eval data
      (Generic.Transcript.append p (fun _ => OracleProtocolSpec.done) tr ⟨⟩) =
        ((s.eval data tr).1, out (s.eval data tr).2.1, data) := by
  rw [Choreo.eval_bind]
  change ((s.eval data tr).1 ++ [], out (s.eval data tr).2.1, (s.eval data tr).2.2) = _
  rw [List.append_nil, kept]

/-- Split the return transcript before specializing the script to the slot rounds. -/
private theorem bind_retained {B : OracleBundle} {A V : Type} {p tail : OracleProtocolSpec}
    [Choreo.HasUniformChallenges p] [Choreo.HasUniformChallenges tail]
    (mix : (Fin 5 → F128) → Script B B A p) (output : (Fin 5 → F128) → A → V) (data : B.Data)
    (kept : ∀ z tr, ((mix z).eval data tr).2.2 = data)
    (next : (Fin 5 → F128) → V → Script B .empty Unit tail)
    (mid : (Fin 5 → F128) × V → B.Data → Prop)
    {state : Prop} {err : Errors (OracleProtocolSpec.challenge (Fin 5 → F128)
      (FreeM.append p fun _ => OracleProtocolSpec.done))} (cost : Errors tail) :
    let child := fun z => (mix z).bind fun result =>
      Choreo.done (z, output z result) (OracleMap.id B)
    let grouped := Choreo.challenge (Fin 5 → F128) child
    Checked grouped data state mid err →
    (∀ z tr, let run := (mix z).eval data tr
      let v := output z run.2.1
      (∀ chk ∈ run.1, chk.holds = true) → run.2.2 = data →
      Checked (next z v) data (mid (z, v) data) (fun _ _ => True) cost) →
    Checked (grouped.bind fun y => next y.1 y.2) data state (fun _ _ => True)
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
        (OracleProtocolSpec.challenge (Fin 5 → F128)
          (FreeM.append p fun _ => OracleProtocolSpec.done))
        (fun _ => tail) err fun _ => cost) := by
  intro child grouped slots step
  refine Router.Slots.Checked.bind_evaluated
    (k := fun y : (Fin 5 → F128) × V => next y.1 y.2) (cost := cost) slots ?_
  rintro ⟨z, t⟩
  obtain ⟨tr, ⟨⟩, rfl⟩ : ∃ u v, Generic.Transcript.append p
      (fun _ => OracleProtocolSpec.done) u v = t :=
    ⟨_, _, Generic.Transcript.append_split _ _ t⟩
  let run := (mix z).eval data tr
  have actual : grouped.eval data ⟨z, Generic.Transcript.append p
      (fun _ => OracleProtocolSpec.done) tr ⟨⟩⟩ = (run.1, (z, output z run.2.1), data) :=
    eval_retain (mix z) (fun result => (z, output z result)) data tr (kept z tr)
  rw [actual]
  exact fun ok => step z tr ok (kept z tr)

/-- The schedule cast in a staged batch cannot remove any of its checks. -/
private theorem first_checks {B M : OracleBundle} {A : Type} {p q : OracleProtocolSpec}
    (s : Script B M A p) (phases : PhaseMap p) (rest : A → Batches M)
    (h : (Batches.step s phases rest).Follows q) (data : B.Data) (tr : OracleTranscript q)
    (ok : ∀ chk ∈ (((Batches.step s phases rest).run q h).eval data tr).1,
      chk.holds = true) :
    ∃ t : OracleTranscript p, ∀ chk ∈ (s.eval data t).1, chk.holds = true := by
  rw [Batches.run] at ok
  have first (schedule tail : OracleProtocolSpec)
      (same : schedule = FreeM.append p (fun _ => tail))
      (k : A → Script M .empty Unit tail) (t : OracleTranscript schedule)
      (pass : ∀ chk ∈ ((same.symm ▸ s.bind k : Script B .empty Unit schedule).eval data t).1,
        chk.holds = true) :
      ∃ u : OracleTranscript p, ∀ chk ∈ (s.eval data u).1, chk.holds = true := by
    subst schedule
    obtain ⟨u, v, rfl⟩ : ∃ u v, Generic.Transcript.append p (fun _ => tail) u v = t :=
      ⟨_, _, Generic.Transcript.append_split _ _ t⟩
    erw [Choreo.eval_bind] at pass
    exact ⟨u, fun chk hc => pass chk (List.mem_append_left _ hc)⟩
  exact first q h.choose h.choose_spec.1
    (fun a => (rest a).run h.choose (h.choose_spec.2 a)) tr ok

variable {a : Admitted} {oracles : ConfiguredOracles a}
    {view : Reduce.Cycles.TableView a oracles.bundle} {p : Placement view}
    {host : JoinHost a oracles}

/-- The pending check precedes even the first cycle challenge. -/
private theorem staged_split (source : CycleSource host p) (stmt : host.Statement)
    (rest : CycleResult host source.links p → Batches oracles.bundle)
    {tail : OracleProtocolSpec} (h : (source.staged stmt rest).Follows tail)
    (data : oracles.bundle.Data) (tr : OracleTranscript tail)
    (ok : ∀ chk ∈ (((source.staged stmt rest).run tail h).eval data tr).1, chk.holds = true) :
    host.registered.splits (host.slots stmt) = true := by
  unfold CycleSource.staged Batches.applyBatch at h ok
  obtain ⟨t, passed⟩ := first_checks (source.run stmt) _ rest h data tr ok
  let spec := host.runSpec (keyBatch host source.links).toBatch
  let after := FreeM.append host.afterBatchSpec fun _ => OracleProtocolSpec.done
  obtain ⟨u, v, rfl⟩ : ∃ u v, Generic.Transcript.append spec (fun _ => after) u v = t :=
    ⟨_, _, Generic.Transcript.append_split spec (fun _ => after) t⟩
  unfold CycleSource.run at passed
  erw [Choreo.eval_bind] at passed
  unfold JoinHost.runWith at passed
  erw [Choreo.eval_check] at passed
  exact of_decide_eq_true (passed _ (List.mem_append_left _ List.mem_cons_self))

open Router.Cycles

private theorem virtual_projection {B : OracleBundle} {domain : Router.Slots.TraceDomain}
    {exit : ExitShape} (gs : List (RoutedGather B)) (hne : gs ≠ [])
    (eq : VirtualOutput domain exit = ConfiguredOutput domain exit gs)
    (v : VirtualOutput domain exit) :
    Join.slotOutput gs (cast eq v) = v.toOutput ∧ Join.prefixOf gs (cast eq v) = some v := by
  cases gs with
  | nil => exact (hne rfl).elim
  | cons => exact ⟨rfl, rfl⟩

private theorem bound_projection {exit : ExitShape} (binding : SlotBinding host)
    (same : host.exit = exit) (hne : host.registered.gathers ≠ [])
    (eq : VirtualOutput ⟨a.logT⟩ exit =
      ConfiguredOutput ⟨a.logT⟩ host.exit host.registered.gathers)
    (v : VirtualOutput ⟨a.logT⟩ exit) :
    let stmt := binding.statement (cast eq v)
    host.native.view stmt = Join.cycleInput a v.toOutput ∧
      host.registered.splits (host.slots stmt) = (host.registered.ofOutput v).isSome ∧
      host.registered.joinedOf (host.slots stmt) = (host.registered.ofOutput v).getD [] := by
  subst exit
  obtain ⟨slot, pending⟩ := virtual_projection host.registered.gathers hne eq v
  intro stmt
  dsimp only [stmt]
  rw [binding.input, binding.keeps, slot]
  unfold Join.Registered.splits Join.Registered.joinedOf
  rw [pending]
  exact ⟨rfl, rfl, rfl⟩

private theorem checked_cycles (source : CycleSource host p) (b : SlotBinding host)
    {exit : ExitShape} (same : host.exit = exit) (hne : host.registered.gathers ≠ [])
    (eq : VirtualOutput ⟨a.logT⟩ exit =
      ConfiguredOutput ⟨a.logT⟩ host.exit host.registered.gathers)
    (v : VirtualOutput ⟨a.logT⟩ exit) (data : oracles.bundle.Data)
    (rest : CycleResult host source.links p → Batches oracles.bundle)
    {tail : OracleProtocolSpec} [Choreo.HasUniformChallenges tail] (cost : Errors tail)
    (h : (source.staged (b.statement (cast eq v)) rest).Follows tail) :
    let stmt := b.statement (cast eq v)
    let joined := host.registered.joinedOf (host.slots stmt)
    let target := Checked ((source.staged stmt rest).run tail h) data
      ((v, data) ∈ Router.Slots.Virtual.outputLanguage source.routing
        host.registered.gathers exit)
      (fun _ _ => True) cost
    (host.native.view stmt = Join.cycleInput a v.toOutput →
      host.registered.splits (host.slots stmt) = true →
      host.registered.split v.pending v.portExit = some joined →
      joined.map Prod.fst = host.registered.joinProviders →
      Join.claimValue joined = v.trace → target) → target := by
  intro stmt joined target accepted
  obtain ⟨projection, split, parts⟩ := bound_projection b same hne eq v
  by_cases ok : host.registered.splits (host.slots stmt) = true
  · have present : (host.registered.ofOutput v).isSome := split.symm.trans ok
    obtain ⟨xs, hx⟩ := Option.isSome_iff_exists.mp present
    have hj : joined = xs := parts.trans (by rw [hx]; rfl)
    have actual : host.registered.split v.pending v.portExit = some joined := by
      rw [hj]
      exact hx
    exact accepted projection ok actual
      (Join.split_providers _ _ _ actual) (Join.split_claimValue _ _ _ actual)
  · exact ⟨Router.Slots.Checked.rejected fun tr success =>
      ok (staged_split source stmt rest h data tr success.1)⟩

/-- The last trace and RAM gathers guarantee that the configured result is virtual. -/
private theorem virtual_type {B : OracleBundle} {domain : Router.Slots.TraceDomain}
    {e exit : ExitShape} {gs : List (RoutedGather B)} (same : e = exit) (hne : gs ≠ []) :
    VirtualOutput domain exit = ConfiguredOutput domain e gs := by
  subst e
  cases gs with
  | nil => exact (hne rfl).elim
  | cons => rfl

/-- The retained pair feeds the checked cycle batch and its remaining batches.
Only evaluated slot transcripts with passing checks and a successful pending split
need the cycle certificate. Its initial state still asks for the five folds and the
scaled joint residual. Neither follows from the pending split alone.

The common tail schedule types the continuation on all returns. The price of the
grouped draw and the prefix is followed by exactly the supplied suffix prices.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending::split` -/
theorem evaluated_slot_checked
    (p : Placement view) (prog : Memory.Bytecode.NativeConfiguration a)
    (data : oracles.bundle.Data) (f : Straddle.Family) (x : Point p.frame f)
    (msg : Message f) (sent : Straddle.ValueFields F128)
    (checked : decode f msg = some sent)
    (pre : List (RoutedGather oracles.bundle))
    (route : Straddle.Family → ℕ → ℕ)
    (live : ∀ i < (p.frame.census f).live, route f i = ((Placed.table p data f).row i).cycle)
    (routing : Router.Slots.NativeRouting ⟨a.logT⟩ oracles.bundle)
    (input : Router.Slots.Input ⟨a.logT⟩)
    (sums : routing.SumsToClaim) (terms : routing.FinalValueMatches)
    (exit : ExitShape)
    {err : Errors (OracleProtocolSpec.challenge (Fin 5 → F128)
      (FreeM.append (prefixProtocolSpec exit) fun _ => OracleProtocolSpec.done))}
    (price : err ⟨.inl ⟨⟩, rfl⟩ = Ledger.nodeError 1)
    (prices : ∀ z, errChild oracleRoles err z =
      combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (prefixProtocolSpec exit)
        (fun _ => OracleProtocolSpec.done) (prefixRoundError exit) fun _ _ => 0)
    (hosts : (Fin 5 → F128) → JoinHost a oracles)
    (source : ∀ z, CycleSource (hosts z) p)
    (bindings : ∀ z, SlotBinding (hosts z))
    (routes : ∀ z, (source z).routing = routing)
    (exits : ∀ z, (hosts z).exit = exit)
    (rest : ∀ z, CycleResult (hosts z) (source z).links p → Batches oracles.bundle)
    {tail : OracleProtocolSpec} [Choreo.HasUniformChallenges tail] (cost : Errors tail) :
    let truth := Straddle.trueFields a.logT (shape p.frame f)
      (Placed.witness p prog data f) (records x) (theta x)
    let δ := sent.discrepancy truth
    let prior := (pre.map fun g => g.residual a.logT data).sum
    let sample := fun z : Fin 5 → F128 =>
      (⟨x, msg, sent, checked, ![z 0, z 1, z 2]⟩ : Sample p.frame f)
    let gs := fun z =>
      let g := (sample z).gather (Placed.fixed p prog route)
      pre ++ [g.gather, g.ram]
    let lanes := fun z : Fin 5 → F128 => ![z 3, z 4]
    let mix := fun z => prefixProtocol (slotsNative routing input (lanes z)) a.logT (gs z) exit
      (prefixClaims input (lanes z) (gs z))
    let output := fun z (result : PrefixOutput exit) => virtualOutput input (lanes z) (gs z) result
    let child := fun z => (mix z).bind fun result =>
      Choreo.done (z, output z result) (OracleMap.id oracles.bundle)
    let grouped := Choreo.challenge (Fin 5 → F128) child
    ∀ gathers : ∀ z, (hosts z).registered.gathers = gs z,
    let nonempty : ∀ z, (hosts z).registered.gathers ≠ [] := by
      intro z
      rw [gathers z]
      simp [gs]
    let pack := fun z => virtual_type (domain := ⟨a.logT⟩) (exits z) (nonempty z)
    let statement := fun z (v : VirtualOutput ⟨a.logT⟩ exit) =>
      (bindings z).statement (cast (pack z) v)
    let batches := fun z v => (source z).staged (statement z v) (rest z)
    ∀ follows : ∀ z v, (batches z v).Follows tail,
    let next := fun z v => (batches z v).run tail (follows z v)
    (∀ z (tr : OracleTranscript (prefixProtocolSpec exit)),
      let run := (mix z).eval data tr
      let v := output z run.2.1
      let stmt := statement z v
      let reg := (hosts z).registered
      let joined := reg.joinedOf ((hosts z).slots stmt)
      (∀ chk ∈ run.1, chk.holds = true) →
      run.2.2 = data →
      v.input = input → v.claims.laneCoefficients = lanes z →
      v.count = reg.gathers.length →
      (hosts z).native.view stmt = Join.cycleInput a v.toOutput →
      reg.splits ((hosts z).slots stmt) = true →
      reg.split v.pending v.portExit = some joined →
      joined.map Prod.fst = reg.joinProviders → Join.claimValue joined = v.trace →
      Checked (next z v) data
        ((v, data) ∈ Router.Slots.Virtual.outputLanguage (source z).routing reg.gathers exit)
        (fun _ _ => True) cost) →
    Checked (grouped.bind fun y => next y.1 y.2) data
      ((input, data) ∈ Router.Slots.inputLanguage routing ∧ prior = 0 ∧ δ = 0)
      (fun _ _ => True)
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
        (OracleProtocolSpec.challenge (Fin 5 → F128)
          (FreeM.append (prefixProtocolSpec exit) fun _ => OracleProtocolSpec.done))
        (fun _ => tail) err fun _ => cost) := by
  intro truth δ prior sample gs lanes mix output child grouped gathers nonempty pack
    statement batches follows next cycles
  let mid := fun y : (Fin 5 → F128) × VirtualOutput ⟨a.logT⟩ exit =>
    fun d => (y.2, d) ∈ Router.Slots.Virtual.outputLanguage routing (gs y.1) exit
  have slots : Checked grouped data
      ((input, data) ∈ Router.Slots.inputLanguage routing ∧ prior = 0 ∧ δ = 0) mid err :=
    grouped_mix_checked p prog data f x msg sent checked pre route live routing input sums terms
      exit (fun z v => (z, v)) mid price prices (fun _ _ _ h => h)
  have kept : ∀ z tr, ((mix z).eval data tr).2.2 = data := by
    intro z tr
    have script : mix z = prefixProtocol (slotsNative routing input (lanes z)) a.logT (gs z)
        exit (prefixClaims input (lanes z) (gs z)) := rfl
    rw [script]
    exact prefix_data (slotsNative routing input (lanes z)) a.logT (gs z) exit
      (prefixClaims input (lanes z) (gs z)) data tr
  refine bind_retained mix output data kept next mid cost slots ?_
  intro z tr run v ok same
  have count : v.count = (hosts z).registered.gathers.length :=
    congrArg List.length (gathers z).symm
  have close := cycles z tr
  have evaluated : (mix z).eval data tr = run := rfl
  rw [evaluated] at close
  have cert := checked_cycles (source z) (bindings z) (exits z) (nonempty z) (pack z)
    v data (rest z) cost (follows z v) (close ok same rfl rfl count)
  refine cert.weaken ?_ (fun _ _ h => h)
  rw [routes z, gathers z]
  exact id

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
