import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Memory
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Prices
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.SoundnessTree
import BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Host.Composition
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Links
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Materialization
import BinaryJoltQed.Piop.Router.Slots.Proofs.GatherSoundness

/-!
# Binding the crossing weights after the cycle batch

The terminal opening fixes the key weight and the pushed trace value. A false
pair fixes a family, hence a coordinate, before the vector is drawn. The port
member only needs their linear combination. The RAM endpoints retain their
slot coefficient, even when the new trace coefficient is zero.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingWeight

open scoped ENNReal
open Interactive Interaction OracleComp PFunctor FreeM Verifier Verifier.Transcript
open Router.Cycles Integer.Bridge Reduce.Ports Reduce.Ports.Epoch1
open Router.Slots (Checked Errors)
open Memory.Bytecode.HostComposition (errors)
open JoinHost (CrossingInput)
open private Integer.Bridge.JoinHost.Ensures Integer.Bridge.JoinHost.bind_ensures
  Integer.Bridge.JoinHost.bigintPrepare_data
  Integer.Bridge.JoinHost.productRounds_data Integer.Bridge.JoinHost.afterBatch_result from
  BinaryJoltQed.Piop.Integer.Bridge.Proofs.Statements.Join

variable {a : Admitted} {o : ConfiguredOracles a} {host : JoinHost a o}
    {v : Reduce.Cycles.TableView a o.bundle} {p : Placement v}
    (source : CycleSource host p) (result : (keyBatch host source.links).batch.Out)

/-- The reported pair, with the key opening in occupied-family order. -/
def reported (f : StraddleFamily) (c : CrossingInput o.bundle) : F128 × F128 :=
  let keys := keyOutput host (geometry := .ofPlaced p.frame)
    (matchesGeometry_of_families host source.families) source.links result
  ((List.ofFn keys.cells.weights).getD ((occupiedFamilies (portGeometry p.frame)).idxOf f) 0,
    c.pushedTrace)

/-- Both sums use the physical indicator reads at the batch's cycle point.
There is no decoding or one-hot assumption. -/
def rowSums (data : o.bundle.Data) (f : StraddleFamily) (c : CrossingInput o.bundle) :
    F128 × F128 :=
  let keys := keyOutput host (geometry := .ofPlaced p.frame)
    (matchesGeometry_of_families host source.families) source.links result
  let u := keyPoint (portGeometry p.frame) (List.ofFn keys.links.draws) f
  let r := host.cyclePoint ((keyBatch host source.links).joinOutput result) ∘ Fin.cast p.trace
  let rows := placedRows p.frame (p.bit data)
  (∑ g, jointTable (.ofPlaced p.frame) f u g * (rows f g).cycleAt r,
   ∑ g, c.traceWeight (vertexIndex g) * (rows f g).cycleAt r)

/-- Before the draw, the lookup uses zero only as a placeholder for the unused scale. -/
def Separate (data : o.bundle.Data) : Prop :=
  let out := (keyBatch host source.links).joinOutput result
  ∀ f, (portGeometry p.frame).occupied f = true → ∀ c,
    (host.crossingInputs out 0).find? (fun x => x.crossing.family == f) = some c →
    reported source result f c = rowSums source result data f c

/-- Only the combined weight is carried across the draw. -/
def Combined (data : o.bundle.Data) (betas : Fin host.families.crossingCount → F128) : Prop :=
  let out := (keyBatch host source.links).joinOutput result
  ∀ f, (portGeometry p.frame).occupied f = true → ∀ c,
    (host.crossingInputs out betas).find? (fun x => x.crossing.family == f) = some c →
    let actual := rowSums source result data f c
    let claim := reported source result f c
    actual.1 + c.traceScale * actual.2 = claim.1 + c.traceScale * claim.2

/-- Changing the draw changes exactly one field in the selected entry. The
index is obtained from the actual zip, so a lone store uses coordinate zero. -/
private theorem find_scale {B : OracleBundle} (f : StraddleFamily)
    (alpha : F128) (point : Fin wordBits → F128) (c : CrossingInput B)
    (xs : List (Join.CrossingGather B)) (ys : List F128) (n : ℕ) :
    let find := fun β : Fin n → F128 =>
      ((xs.zip ((List.ofFn β).zip ys)).map fun e =>
        (⟨e.1, e.2.1, e.2.2, alpha, point⟩ : CrossingInput B)).find?
          (fun x => x.crossing.family == f)
    find 0 = some c → ∃ j : Fin n, ∀ β, find β = some { c with traceScale := β j } := by
  dsimp only
  induction n generalizing xs ys with
  | zero => simp
  | succ n ih =>
    cases xs with
    | nil => simp
    | cons x xs =>
      cases ys with
      | nil => simp
      | cons y ys =>
        intro hit
        by_cases head : (x.family == f) = true
        · simp only [List.ofFn_succ, List.zip_cons_cons, List.map_cons, List.find?_cons,
            head, Option.some.injEq] at hit
          subst c
          refine ⟨0, fun β => ?_⟩
          simp only [List.ofFn_succ, List.zip_cons_cons, List.map_cons, List.find?_cons,
            head]
        · have miss := Bool.eq_false_iff.mpr head
          simp only [List.ofFn_succ, List.zip_cons_cons, List.map_cons, List.find?_cons,
            miss] at hit
          obtain ⟨j, hj⟩ := ih xs ys hit
          refine ⟨j.succ, fun β => ?_⟩
          simp only [List.ofFn_succ, List.zip_cons_cons, List.map_cons, List.find?_cons,
            miss]
          exact hj (fun k => β k.succ)

/-- Project any fixed coordinate of a uniform vector. Swap that coordinate
with an independent scalar, retaining all other coordinates. -/
private theorem marginal {n : ℕ} (j : Fin n) (event : F128 → Prop) :
    Pr{let β ← $ᵗ (Fin n → F128)}[event (β j)] =
      Pr{let b ← $ᵗ F128}[event b] := by
  let swap : ((Fin n → F128) × F128) ≃ (F128 × (Fin n → F128)) :=
    { toFun := fun x => (x.1 j, fun k => if k = j then x.2 else x.1 k)
      invFun := fun y => ((fun k => if k = j then y.1 else y.2 k), y.2 j)
      left_inv := by
        intro x
        refine Prod.ext (funext fun k => ?_) ?_
        · by_cases h : k = j <;> simp [h]
        · simp
      right_inv := by
        intro y
        refine Prod.ext ?_ (funext fun k => ?_)
        · simp
        · by_cases h : k = j <;> simp [h] }
  rw [← SampleableType.prEvent_uniformSample_fst (β := F128)
    (fun x : Fin n → F128 => event (x j))]
  exact (SampleableType.prEvent_uniformSample_equiv swap (fun x => event x.1)).trans
    (SampleableType.prEvent_uniformSample_fst event)

private theorem one_coordinate {n : ℕ} (j : Fin n) (event : F128 → Prop)
    (unique : {b | event b}.Subsingleton) :
    Pr{let β ← $ᵗ (Fin n → F128)}[event (β j)] ≤ Ledger.nodeError 1 := by
  rw [marginal]
  change _ ≤ ((1 : ℕ) : ℝ≥0∞) / (Fintype.card F128 : ℝ≥0∞)
  rw [Nat.cast_one, one_div]
  by_cases existsBad : ∃ b, event b
  · obtain ⟨b, hb⟩ := existsBad
    exact (prEvent_mono _ _ (fun t => t = b) fun _ ht => unique ht hb).trans
      (SampleableType.prEvent_uniformSample_eq_singleton b).le
  · exact (prEvent_eq_zero_of_forall_not _ _ (not_exists.mp existsBad)).trans_le bot_le

/-- A single discrepant occupied family suffices for the entire vector event.
The exceptional scalar can be zero.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::Straddles::bind` -/
theorem combined_bound (data : o.bundle.Data) (wrong : ¬ Separate source result data) :
    Pr{let β ← $ᵗ (Fin host.families.crossingCount → F128)}[Combined source result data β] ≤
      Ledger.nodeError 1 := by
  unfold Separate at wrong
  obtain ⟨f, bad⟩ := not_forall.mp wrong
  obtain ⟨active, bad⟩ := not_imp.mp bad
  obtain ⟨c, bad⟩ := not_forall.mp bad
  obtain ⟨hit, differ⟩ := not_imp.mp bad
  let out := (keyBatch host source.links).joinOutput result
  obtain ⟨j, selects⟩ := find_scale f (host.scalarAlpha out.linked.statement)
    (host.bitPoint out) c host.registered.crossings
    (host.registered.crossingWeights (List.ofFn out.values)) host.families.crossingCount hit
  let actual := rowSums source result data f c
  let claim := reported source result f c
  let event := fun b : F128 => actual.1 + b * actual.2 = claim.1 + b * claim.2
  have bound := one_coordinate j event
    (traceScale_binds (W := claim.1) (t := claim.2) (W' := actual.1) (t' := actual.2) differ)
  refine (prEvent_mono _ _ _ ?_).trans bound
  intro β ok
  have eq := ok f active { c with traceScale := β j } (selects β)
  dsimp only [event, actual, claim, reported, rowSums, CrossingInput.traceWeight] at eq ⊢
  exact eq

/-- The equation on the actual port input. The read and value points,
protection weights and RAM claims may all be chosen after the crossing draw.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_straddle` -/
theorem combined_iff_members (cycle : CycleResult host source.links p)
    (data : o.bundle.Data)
    (claims : MemoryClaims (geometry := portGeometry p.frame) source.native v
      ((Crossings.fromRouter cycle.after).sources source.records))
    (params : ∀ f, (portGeometry p.frame).occupied f = true →
      Parameters (.ofPlaced p.frame) f) :
    Combined source cycle.result data cycle.after.betas ↔
      ∀ f, ∀ h : (portGeometry p.frame).occupied f = true,
        let input := cycle.ports source.records claims
        (Reduce.Ports.Epoch1.linkWeightsMember (.ofPlaced p.frame) f input (params f h)).sum
            (placedRows p.frame (p.bit data)) =
          MemberKind.linkWeights.target (.ofPlaced p.frame) f input (params f h) := by
  unfold Combined
  apply forall_congr'
  intro f
  apply forall_congr'
  intro h
  obtain ⟨c, hc⟩ := cycle.has_crossing f h
  have found := hc
  unfold Crossings.fromRouter at found
  rw [cycle.same] at found
  have point := congrArg host.cyclePoint cycle.same
  rw [found]
  simp only [Option.some.injEq, forall_eq']
  rw [linkWeights_sum]
  simp only [add_mul, Finset.sum_add_distrib, mul_assoc, ← Finset.mul_sum]
  simp only [MemberKind.target, CycleResult.ports, hc, MemoryClaims.familyMemory, h,
    ↓reduceIte, KeyOutput.familyInput, point, reported, rowSums]
  rfl

/-- No coordinate means no move. Every positive width has one challenge node. -/
def draw_error (n : ℕ) : Errors (drawSpec n) :=
  fun _ => if n = 0 then 0 else Ledger.nodeError 1

/-- The draw is the entire crossing charge. The coverage check and the rest
of the post-batch computation have zero charge here. -/
def after_error (host : JoinHost a o) : Errors host.afterBatchSpec :=
  errors (p := drawSpec host.families.crossingCount)
    (q := FreeM.append (bigintSpec host.registered.bigintDrawCount) fun _ =>
      FreeM.append (productRoundsSpec host.productShape) fun _ => OracleProtocolSpec.done)
    (draw_error _) (fun _ => 0)

private theorem draw_price (n : ℕ) (path : Path (drawSpec n)) :
    (∑ c ∈ challengeNodesOn oracleRoles _ path, draw_error n c) =
      if n = 0 then 0 else Ledger.nodeError 1 := by
  cases n with
  | zero => simp [draw_error]
  | succ n =>
    obtain ⟨_, ⟨⟩⟩ := path
    erw [sum_challengeNodesOn_receiver rfl, challengeNodesOn_pure, Finset.sum_empty, add_zero]
    rfl

/-- The full path pays once for either one or two occupied families, and
nothing when the script omits the vector. -/
theorem after_price (host : JoinHost a o) (path : Path host.afterBatchSpec) :
    (∑ c ∈ challengeNodesOn oracleRoles _ path, after_error host c) =
      if host.families.crossingCount = 0 then 0 else Ledger.nodeError 1 := by
  simp only [JoinHost.afterBatchSpec, after_error, errors, sum_challengeNodesOn_combineDraw,
    Finset.sum_const_zero, add_zero, draw_price]

attribute [local instance] drawUniformChallenges bigintUniformChallenges productRoundsUniformChallenges

private theorem vector_checked {B : OracleBundle} (data : B.Data) (n : ℕ)
    (keep before : Prop) (after : (Fin n → F128) → Prop)
    (empty : n = 0 → before)
    (bound : ¬ before → Pr{let β ← $ᵗ (Fin n → F128)}[after β] ≤ Ledger.nodeError 1) :
    Checked (drawVector B n ()) data (keep ∧ before)
      (fun β _ => keep ∧ after β) (draw_error n) := by
  cases n with
  | zero =>
    exact ⟨.done fun hn accepted => hn ⟨accepted.2.1, empty rfl⟩⟩
  | succ n =>
    refine ⟨.oracleChallenge (fun β : Fin (n + 1) → F128 => keep ∧ after β)
      (fun bad => ?_) fun _ => .done fun hn accepted => hn accepted.2⟩
    change Pr{let β ← $ᵗ (Fin (n + 1) → F128)}[keep ∧ after β] ≤ Ledger.nodeError 1
    by_cases held : keep
    · exact (prEvent_mono _ (fun β => keep ∧ after β) after fun _ ok => ok.2).trans
        (bound fun h => bad ⟨held, h⟩)
    · exact (prEvent_eq_zero_of_forall_not _ _ (fun _ h => held h.1)).trans_le bot_le

private theorem separate_empty (data : o.bundle.Data) (empty : host.families.crossingCount = 0) :
    Separate source result data := by
  have none := List.length_eq_zero_iff.mp (host.registered.crossings_length.trans empty)
  dsimp only [Separate]
  intro f _ c hit
  simp [JoinHost.crossingInputs, none] at hit

/-- Facts of the evaluated script, independent of either weight predicate.
They also apply when the pre-draw state is false. -/
theorem after_facts (out : host.Output) (data : o.bundle.Data)
    (tr : OracleTranscript host.afterBatchSpec)
    (checks : ∀ chk ∈ ((host.afterBatch out).eval data tr).1, chk.holds = true) :
    let r := ((host.afterBatch out).eval data tr).2
    r.1.output = out ∧ r.2 = data ∧
    (host.registered.integer = none →
      host.otherCounts r.1.output r.1.outcome = host.advice r.1.output) ∧
    (host.crossingPrefix r.1).map (fun entry => (entry.ram, entry.alpha)) =
      host.registered.ram.map (fun g => (g, host.scalarAlpha out.linked.statement)) := by
  intro r
  obtain ⟨same, preserved, coverage⟩ :=
    Integer.Bridge.JoinHost.afterBatch_result host out data tr checks
  refine ⟨same, preserved, coverage, ?_⟩
  have eq : r.1.output = out := same
  rw [host.crossingPrefix_ram, eq]

private theorem carry_checks {B : OracleBundle} {X : Type} {q : OracleProtocolSpec}
    [Choreo.HasUniformChallenges q] {s : Choreo .oracle (.base B) B Unit Unit X q}
    {d : B.Data} {state : Prop} {post : X → B.Data → Prop}
    (h : Integer.Bridge.JoinHost.Ensures s d fun x u => post x u → state) :
    Checked s d state post (fun _ => 0) :=
  ⟨HostProofs.staticTree fun tr accepted => h tr accepted.1 accepted.2⟩

/-- Bind the original script, retaining its checks. The caller puts all
unaffected obligations (including openings and pending targets) in `keep`.
The continuation receives only the combined equations for these pairs.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem after_checked (data : o.bundle.Data) (keep : Prop) :
    let out := (keyBatch host source.links).joinOutput result
    Checked (host.afterBatch out) data (keep ∧ Separate source result data)
      (fun r d => keep ∧ Combined source result data r.betas ∧ r.output = out ∧ d = data ∧
        (host.registered.integer = none →
          host.otherCounts r.output r.outcome = host.advice r.output) ∧
        (host.crossingPrefix r).map (fun entry => (entry.ram, entry.alpha)) =
          host.registered.ram.map (fun g => (g, host.scalarAlpha out.linked.statement)))
      (after_error host) := by
  intro out
  have draw := vector_checked (B := o.bundle) data host.families.crossingCount keep
    (Separate source result data) (Combined source result data)
    (separate_empty source result data) (combined_bound source result data)
  unfold JoinHost.afterBatch
  refine Router.Slots.Checked.bind
    (q := FreeM.append (bigintSpec host.registered.bigintDrawCount) fun _ =>
      FreeM.append (productRoundsSpec host.productShape) fun _ => OracleProtocolSpec.done)
    (cost := fun _ => 0) draw ?_
  intro betas d
  refine carry_checks ?_
  refine Integer.Bridge.JoinHost.bind_ensures
    (first := bigintPrepare o.bundle (host.prepareBigint out) host.registered.bigintDrawCount ())
    (Integer.Bridge.JoinHost.bigintPrepare_data _ _ d) ?_
  intro bigint
  refine Integer.Bridge.JoinHost.bind_ensures
    (first := productRounds o.bundle host.advicePresent
      (fun index tables => (host.honestCounts out tables).getD index 0) 0 host.productShape ())
    (Integer.Bridge.JoinHost.productRounds_data _ _ _ _ d) ?_
  intro outcome tr checks valid
  exact ⟨valid.1, valid.2.1⟩

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingWeight
