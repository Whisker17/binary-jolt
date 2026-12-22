import BinaryJoltQed.Piop.Ledger.Proofs.Epoch1.Coverage
import BinaryJoltQed.Piop.Ledger.Proofs.Epoch1.Identifiers

/-!
# Structure of the epoch-1 schedule

The schedule reaches each draw site and each batch at most once, so the ledger node identifiers
are distinct. The ledger parts of each priced binary draw add up to its physical loss. A
reserved M table always runs a nonempty front. An empty M table adds the pointer check, and
without Zbc and Xgf128 the advice consumer's bytecode challenge, to the path without M, and
nothing else. The schedule yields exactly the live rows of Rust's BitZ coverage table, with their
executions, coordinates and subdraws. A public program checks its halt before the bytecode
challenges, and under growth the cycle reduction defers its family residual to the column
endpoint check after the 128 absorbed partials. The selected modulus is the one Rust's prime
source admits. The transcript boundaries of the crossings, the products and the slot stage
follow Rust's order.

## Main results

* `ReplayShape.sites_nodup`, `ReplayShape.window_stages_nodup`: one draw per site and one
  window per batch.
* `ReplayShape.node_ids_nodup`: the ledger node identifiers are distinct.
* `ReplayShape.part_losses_sum`: the parts of a priced binary draw charge its physical loss.
* `ReplayShape.steps_empty_eq_absent`, `ReplayShape.nodes_empty_eq_absent`,
  `ReplayShape.bytecodeChallenges_empty`: an empty M table against a missing one.
* `ReplayShape.reserved_draws_lambda`: a reserved M table draws the front's $\lambda$.
* `ReplayShape.scheduleRows_eq`: the schedule's coverage rows are Rust's live rows.
* `ReplayShape.public_halt`, `ReplayShape.deferred_closure`: the halt check and the growth
  closure.
* `FrontShape.selected_admitted`: the selected modulus is the one the prime source admits.
* `ReplayShape.straddle_boundary`, `ReplayShape.product_boundary`, `ReplayShape.slot_exits`:
  the checks and absorbs between draws.
-/

namespace BinaryJoltQed.Piop.Ledger.Epoch1

namespace ReplayShape

variable (shape : ReplayShape)

private theorem bytecode_steps :
    (plainLinear (.challenges .bytecode) shape.bytecodeChallenges).map Event.step =
      [.draw (.challenges .bytecode)] := by
  have h : shape.bytecodeChallenges ≠ 0 := by unfold bytecodeChallenges; omega
  simp [plainLinear, draw, fieldDraw, group, GroupKind.len, coordinates, h, Event.step]

private theorem bytecode_nodes :
    (plainLinear (.challenges .bytecode) shape.bytecodeChallenges).flatMap Event.nodes =
      [⟨.draw (.challenges .bytecode) 0, .binary 1⟩] := by
  have h : shape.bytecodeChallenges ≠ 0 := by unfold bytecodeChallenges; omega
  simp [plainLinear, draw, fieldDraw, group, GroupKind.len, coordinates, h, Event.nodes,
    Squeeze.nodes, Guard.priced, Field.price, phaseLoss, GroupKind.loss, relationBit]

/-- An empty M table adds only the pointer check to the steps of a configuration without M.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_prepared_stream` -/
theorem steps_empty_eq_absent :
    ({ shape with m := .empty } : ReplayShape).steps =
      (.check .noPointer : Step) :: ({ shape with m := .absent } : ReplayShape).steps := by
  simp only [steps, schedule, bytecodeEvents, List.map_append, bytecode_steps]
  rfl

/-- An empty M table charges the same ledger as a configuration without M. -/
theorem nodes_empty_eq_absent :
    ({ shape with m := .empty } : ReplayShape).nodes =
      ({ shape with m := .absent } : ReplayShape).nodes := by
  simp only [nodes, schedule, bytecodeEvents, List.flatMap_append, bytecode_nodes]
  rfl

/-- **An empty M table still enables the advice consumer**: without Zbc and Xgf128 the bytecode
batch draws one more challenge than without M. With either of them, M adds none.
`crates/binary-jolt-arith/src/configuration/port.rs::Configuration::adv` -/
theorem bytecodeChallenges_empty :
    ({ shape with m := .empty } : ReplayShape).bytecodeChallenges =
      ({ shape with m := .absent } : ReplayShape).bytecodeChallenges +
        (!(shape.zbc || shape.xgf128)).toNat := by
  cases hz : shape.zbc <;> cases hx : shape.xgf128 <;>
    simp [bytecodeChallenges, mConfigured, pairReads, crossings, hz, hx] <;> omega

/-- A reserved M table runs the BitZ front, which always draws $\lambda$. -/
theorem reserved_draws_lambda (hfront : shape.front.isSome) :
    (shape.squeezeAt .fqLambda).isSome := by
  cases hm : shape.m with
  | absent | empty => simp [front, hm] at hfront
  | reserved bridge fr =>
    have he : fr.equations ≠ 0 := fr.layout.equationCount_pos.ne'
    let s : Squeeze := ⟨.fqLambda, fr.field, .phase 1,
      [group (.linear (3 * fr.equations)) 0], []⟩
    have hs : Event.squeeze s ∈ fieldDraw .fqLambda fr.field (.phase 1)
        [group (.linear (3 * fr.equations)) 0] := by
      simp [s, fieldDraw, group, GroupKind.len, coordinates, he]
    have hm' : s ∈ shape.squeezes := by
      apply List.mem_filterMap.mpr
      refine ⟨.squeeze s, ?_, rfl⟩
      simp only [schedule, frontEvents, hm, FrontShape.events, FrontShape.arithmeticEvents,
        List.mem_append, hs, or_true, true_or]
    unfold squeezeAt
    cases ha : shape.squeezes.find? (·.site = .fqLambda) with
    | none => exact False.elim (List.find?_eq_none.mp ha s hm' (by simp [s]))
    | some _ => rfl

/-- **The schedule's coverage rows are the live rows of Rust's BitZ coverage table**, in order,
with their executions, coordinates and subdraws. A shortened window, a dropped draw or a removed
subdraw breaks the equality.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows` -/
theorem scheduleRows_eq : shape.scheduleRows = shape.coverageRows.filter CoverageRow.live := by
  exact shape.live_rows

/-- Every draw site occurs at most once in the schedule, when the auxiliary opening's WHIR
schedule lists each site once. -/
theorem sites_nodup
    (hopening : ∀ front ∈ shape.front, (front.opening.map WhirDraw.site).Nodup) :
    shape.sites.Nodup := by
  exact shape.draw_sites_unique hopening

open scoped List

private def stages (events : List Event) : List Stage :=
  (events.filterMap Event.window?).map Window.stage

private theorem stages_append (a b : List Event) :
    stages (a ++ b) = stages a ++ stages b := by simp [stages]

private theorem stages_branch (p : Prop) [Decidable p] (a b : List Event) :
    stages (if p then a else b) = if p then stages a else stages b := by split <;> rfl

private theorem stages_flatMap {α : Type} (xs : List α) (f : α → List Event) :
    stages (xs.flatMap f) = xs.flatMap fun x => stages (f x) := by
  simp only [stages, List.filterMap_flatMap, List.map_flatMap, Function.comp_def]

private theorem stages_draw (i : Site) (f : Field) (g : Guard) (ps : List (List ChallengeGroup))
    (sh : List (Subdraw × ℕ)) : stages (fieldDraw i f g ps sh) = [] := by
  unfold fieldDraw
  split <;> rfl

private theorem stages_check (c : Check) (es : List Event) :
    stages (.check c :: es) = stages es := rfl

private theorem stages_absorb (a : Absorb) (es : List Event) :
    stages (.absorb a :: es) = stages es := rfl

private theorem stages_phase (s : Site) (gs : List ChallengeGroup) (es : List Event) :
    stages (.phase s gs :: es) = stages es := rfl

private theorem stages_nil : stages [] = [] := rfl

private theorem flatMap_empty {α β : Type} (xs : List α) :
    xs.flatMap (fun _ => ([] : List β)) = [] := by simp [List.flatMap_eq_nil_iff]

private theorem stages_sumcheck (w : Window) : stages (sumcheck w) <+ [w.stage] := by
  unfold sumcheck
  split
  · exact List.nil_sublist _
  · exact .refl _

private theorem sublist_branch (p : Prop) [Decidable p] {a b : List Stage}
    (ha : a <+ b) : (if p then a else []) <+ b := by
  split
  · exact ha
  · exact List.nil_sublist _

private theorem stages_layers (n : ℕ) (windows : ℕ → Window)
    (h : ∀ i, (windows i).stage = .exponentLayer i) :
    ((List.range n).flatMap fun i => stages (sumcheck (windows i))) <+
      (List.range n).map Stage.exponentLayer := by
  generalize List.range n = xs
  induction xs with
  | nil => exact .refl _
  | cons i xs ih =>
    have hi := stages_sumcheck (windows i)
    rw [h i] at hi
    exact hi.append ih

private theorem front_stages :
    ∃ n, stages shape.frontEvents <+
      ([.fqOuter, .fqInner] ++ (List.range n).map Stage.exponentLayer) := by
  cases hm : shape.m with
  | absent | empty =>
    refine ⟨0, ?_⟩
    simp [frontEvents, hm, stages, Event.window?]
  | reserved bridge fr =>
    have hp : stages fr.primeEvents = [] := by
      cases hq : fr.plan.prime <;> simp [FrontShape.primeEvents, hq, stages, Event.window?]
    cases he : fr.plan.toExponentSchedule with
    | none =>
      refine ⟨0, ?_⟩
      simp [frontEvents, hm, FrontShape.events, hp, FrontShape.arithmeticEvents,
        FrontShape.auxiliaryCommitEvents, FrontShape.exponentEvents, he, draw, stages_append,
        stages_check, stages_absorb, stages_nil, stages_draw, stages_branch]
      exact (stages_sumcheck _).append (stages_sumcheck _)
    | some ex =>
      refine ⟨ex.layerCount, ?_⟩
      simp [frontEvents, hm, FrontShape.events, hp, FrontShape.arithmeticEvents,
        FrontShape.auxiliaryCommitEvents, FrontShape.exponentEvents, he, draw, stages_append,
        stages_check, stages_absorb, stages_nil, stages_draw, stages_branch, stages_flatMap]
      rw [← List.append_assoc]
      refine List.Sublist.append ((stages_sumcheck _).append (stages_sumcheck _)) ?_
      exact stages_layers _ (fun i =>
        ⟨.exponentLayer i, .binary, ex.parentVars i, 4, [], [], []⟩) (fun _ => rfl)

private theorem stage_cons {a b c : List Stage} {i : Stage} (ha : a <+ [i]) (hb : b <+ c) :
    a ++ b <+ i :: c := ha.append hb

/-- Every batch has at most one window. -/
theorem window_stages_nodup : (shape.windows.map (·.stage)).Nodup := by
  obtain ⟨n, hn⟩ := shape.front_stages
  let rest : List Stage := [.outer, .slots, .cycles, .read, .image, .value, .bytecode,
    .reduction, .columns]
  have hd : ([Stage.fqOuter, .fqInner] ++ (List.range n).map Stage.exponentLayer ++ rest).Nodup := by
    have hi : Function.Injective Stage.exponentLayer := fun _ _ h => by simpa using h
    simp [rest, List.nodup_append, List.disjoint_left, List.nodup_range.map hi]
  have hs : stages (shape.front.map FrontShape.sparseEvents |>.getD []) = [] := by
    cases h : shape.front <;>
      simp [FrontShape.sparseEvents, draw, stages_append, stages_check, stages_phase, stages_absorb,
        stages_draw, stages_branch, stages_nil]
  have ho : stages (shape.front.map FrontShape.openingEvents |>.getD []) = [] := by
    cases h : shape.front <;>
      simp [FrontShape.openingEvents, draw, stages_branch, stages_flatMap, stages_draw, stages_nil,
        flatMap_empty]
  refine List.Nodup.sublist ?_ hd
  change stages shape.schedule <+ _
  simp only [schedule, outerEvents, slotEvents, slotInputEvents, cycleEvents, readEvents,
    imageEvents, valueEvents, bytecodeEvents, reductionEvents, openingEvents,
    ReplayShape.exit, Epoch1.exit, plainLinear, draw, stages_append, stages_check,
    stages_absorb, stages_flatMap, stages_draw, stages_nil, stages_branch, hs, ho, flatMap_empty,
    ite_self, List.append_nil, List.nil_append, List.append_assoc]
  rw [← List.append_assoc ([Stage.fqOuter, .fqInner])]
  refine hn.append ?_
  unfold rest
  repeat' first
    | exact stages_sumcheck _
    | exact sublist_branch _ (stages_sumcheck _)
    | refine stage_cons (stages_sumcheck _) ?_
    | refine stage_cons (sublist_branch _ (stages_sumcheck _)) ?_

/-- A scheduled window determines the lookup at its stage. -/
theorem windowAt_of_mem {w : Window} (h : Event.rounds w ∈ shape.schedule) :
    shape.windowAt w.stage = some w := by
  have hm : w ∈ shape.windows := List.mem_filterMap.mpr ⟨.rounds w, h, rfl⟩
  unfold windowAt
  cases ha : shape.windows.find? (·.stage = w.stage) with
  | none => exact False.elim (List.find?_eq_none.mp ha w hm (by simp))
  | some found =>
    have heq : found.stage = w.stage := by simpa using List.find?_some ha
    exact congrArg some (List.inj_on_of_nodup_map shape.window_stages_nodup
      (List.mem_of_find?_eq_some ha) hm heq)

/-- **The ledger node identifiers are distinct.** -/
theorem node_ids_nodup : (shape.nodes.map (·.id)).Nodup := by
  exact shape.ledger_ids_unique shape.window_stages_nodup

private def Balanced (parts : List (List ChallengeGroup)) : Prop :=
  ((parts.filter (Epoch1.coordinates · ≠ 0)).map phaseLoss).sum = phaseLoss parts.flatten

private theorem balanced_single (groups : List ChallengeGroup)
    (h : Epoch1.coordinates [groups].flatten ≠ 0) : Balanced [groups] := by
  simp only [List.flatten_singleton] at h
  simp [Balanced, h]

/-- Both parts of a closing gather use relation zero, including when the point is empty. -/
private theorem balanced_gather (bits claims : ℕ) (closing : Bool)
    (h : Epoch1.coordinates (gatherParts (group (.point bits) 0) claims closing).flatten ≠ 0) :
    Balanced (gatherParts (group (.point bits) 0) claims closing) := by
  cases closing with
  | false => exact balanced_single _ h
  | true =>
    cases bits <;>
      simp [Balanced, gatherParts, group, GroupKind.len, Epoch1.coordinates, phaseLoss,
        relationBit, GroupKind.loss, Nat.add_assoc] <;> omega

private structure Valid (s : Squeeze) : Prop where
  nonempty : Epoch1.coordinates s.parts.flatten ≠ 0
  balanced : Balanced s.parts
  guard : ∀ p, s.site = .binaryGather p → s.guard = .phase 2 ∧ s.field = .binary

private def ValidDraws (es : List Event) : Prop := ∀ s, Event.squeeze s ∈ es → Valid s

private theorem valid_append (a b : List Event) :
    ValidDraws (a ++ b) ↔ ValidDraws a ∧ ValidDraws b := by
  simp only [ValidDraws, List.mem_append, or_imp, forall_and]

private theorem valid_branch (p : Prop) [Decidable p] (a b : List Event) (ha : ValidDraws a)
    (hb : ValidDraws b) : ValidDraws (if p then a else b) := by split <;> assumption

private theorem valid_flatMap {α : Type} (xs : List α) (f : α → List Event) :
    ValidDraws (xs.flatMap f) ↔ ∀ x ∈ xs, ValidDraws (f x) := by
  simp only [ValidDraws, List.mem_flatMap]
  constructor
  · exact fun h x hx s hs => h s ⟨x, hx, hs⟩
  · rintro h s ⟨x, hx, hs⟩
    exact h x hx s hs

private theorem valid_draw (i : Site) (f : Field) (g : Guard) (ps : List (List ChallengeGroup))
    (sh : List (Subdraw × ℕ))
    (hb : coordinates ps.flatten ≠ 0 → Balanced ps)
    (hg : ∀ p, i = .binaryGather p → g = .phase 2 ∧ f = .binary) :
    ValidDraws (fieldDraw i f g ps sh) := by
  unfold fieldDraw
  split
  · simp [ValidDraws]
  · rename_i hn
    intro s hs
    simp only [List.mem_singleton, Event.squeeze.injEq] at hs
    subst s
    exact ⟨hn, hb hn, hg⟩

private theorem valid_check (c : Check) (es : List Event) :
    ValidDraws (.check c :: es) ↔ ValidDraws es := by simp [ValidDraws]

private theorem valid_absorb (a : Absorb) (es : List Event) :
    ValidDraws (.absorb a :: es) ↔ ValidDraws es := by simp [ValidDraws]

private theorem valid_phase (i : Site) (gs : List ChallengeGroup) (es : List Event) :
    ValidDraws (.phase i gs :: es) ↔ ValidDraws es := by simp [ValidDraws]

private theorem valid_nil : ValidDraws [] := by simp [ValidDraws]

private theorem valid_sumcheck (w : Window) : ValidDraws (sumcheck w) := by
  unfold sumcheck
  split <;> simp [ValidDraws]

private theorem valid_front (fr : FrontShape) : ValidDraws fr.events := by
  have hp : ValidDraws fr.primeEvents := by
    have h : fr.primeDraws ≠ 0 := by unfold FrontShape.primeDraws; omega
    cases hq : fr.plan.prime with
    | fixed => simp [FrontShape.primeEvents, hq, valid_check, valid_nil]
    | sampled choice =>
      simp only [FrontShape.primeEvents, hq, List.cons_append, List.nil_append, valid_check]
      intro s hs
      simp only [List.mem_singleton, Event.squeeze.injEq] at hs
      subst s
      have hn : coordinates [group (.linear fr.primeDraws) 0].flatten ≠ 0 := by
        simp [group, GroupKind.len, coordinates, h]
      exact ⟨hn, balanced_single _ hn, by simp⟩
  simp only [FrontShape.events, hp, FrontShape.arithmeticEvents, FrontShape.auxiliaryCommitEvents,
    FrontShape.exponentEvents, draw, valid_append, valid_check, valid_absorb,
    valid_flatMap, valid_sumcheck, valid_nil, true_and, and_true]
  repeat' first
    | apply And.intro
    | exact valid_draw _ _ _ _ _ (balanced_single _) (by simp)
    | apply valid_branch
    | simp only [valid_append, valid_check, valid_absorb, valid_sumcheck, valid_nil,
        true_and, and_true]
    | intro

private theorem valid_schedule : ValidDraws shape.schedule := by
  have hf : ValidDraws shape.frontEvents := by
    cases hm : shape.m <;> simp [frontEvents, hm, valid_check, valid_nil, valid_front]
  have hs : ValidDraws ((shape.front.map FrontShape.sparseEvents).getD []) := by
    cases h : shape.front with
    | none => exact valid_nil
    | some fr =>
      simp only [Option.map_some, Option.getD_some, FrontShape.sparseEvents, draw,
        valid_append, valid_check, valid_nil, true_and, and_true]
      repeat' first
        | apply And.intro
        | exact valid_draw _ _ _ _ _ (balanced_single _) (by simp)
        | apply valid_branch
        | simp only [valid_check, valid_phase, valid_absorb, valid_nil]
  have ho : ValidDraws ((shape.front.map FrontShape.openingEvents).getD []) := by
    cases h : shape.front with
    | none => exact valid_nil
    | some fr =>
      simp only [Option.map_some, Option.getD_some, FrontShape.openingEvents, draw]
      apply valid_branch
      · rw [valid_flatMap]
        exact fun _ _ => valid_draw _ _ _ _ _ (balanced_single _) (by simp)
      · exact valid_nil
  simp only [schedule, hf, hs, ho, outerEvents, slotEvents, slotInputEvents, cycleEvents,
    readEvents, imageEvents, valueEvents, bytecodeEvents, reductionEvents, openingEvents,
    ReplayShape.exit, Epoch1.exit, plainLinear, draw, valid_append, valid_check, valid_absorb,
    valid_flatMap, valid_sumcheck, valid_nil, true_and, and_true, Prod.forall]
  repeat' first
    | apply And.intro
    | exact valid_draw _ _ _ _ _ (balanced_single _) (by simp)
    | exact valid_draw _ _ _ _ _ (balanced_gather _ _ _) (by simp)
    | exact valid_draw _ _ _ _ _ (balanced_gather 0 _ _) (by simp)
    | apply valid_branch
    | simp only [valid_append, valid_check, valid_absorb, valid_sumcheck, valid_nil,
        true_and, and_true]
    | intro

private theorem valid_squeeze {s : Squeeze} (hs : s ∈ shape.squeezes) : Valid s := by
  obtain ⟨e, he, heq⟩ := List.mem_filterMap.mp hs
  cases e <;> simp [Event.squeeze?] at heq
  exact shape.valid_schedule _ (heq ▸ he)

/-- Every scheduled draw draws at least one field element. -/
theorem coordinates_pos {squeeze : Squeeze} (hmem : squeeze ∈ shape.squeezes) :
    0 < squeeze.coordinates := by
  exact Nat.pos_of_ne_zero (shape.valid_squeeze hmem).nonempty

/-- **The parts of a priced binary draw charge its physical loss.** Only the closing gather has
two parts: its point and coefficients, then the slot coefficient and multiplier in the same
relation. -/
theorem part_losses_sum {squeeze : Squeeze} (hmem : squeeze ∈ shape.squeezes)
    (hbinary : squeeze.field = .binary) (hpriced : squeeze.guard.priced) :
    (squeeze.nodes.map (binaryLoss ·.price)).sum = squeeze.loss := by
  have h := (shape.valid_squeeze hmem).balanced
  unfold Balanced at h
  let parts := squeeze.parts.filter (Epoch1.coordinates · ≠ 0)
  simp only [Squeeze.nodes, hpriced, Bool.not_true, Bool.false_eq_true, if_false, hbinary,
    List.map_map]
  change (parts.map phaseLoss).sum = _ at h
  conv_lhs at h => rw [← List.zipIdx_map_fst 0 parts, List.map_map]
  exact h

/-- A binary gather always sends a nonce: its loss is priced at least 2.
`crates/binary-jolt-verifier/src/grinding.rs::PlanEntry::priced` -/
theorem binaryGather_nonce {product : Product} {squeeze : Squeeze}
    (hat : shape.squeezeAt (.binaryGather product) = some squeeze) :
    squeeze.nonce = some (.binary (nonceBits (max squeeze.loss 2))) := by
  have site : squeeze.site = .binaryGather product := by simpa using List.find?_some hat
  obtain ⟨guard, field⟩ := (shape.valid_squeeze (List.mem_of_find?_eq_some hat)).guard _ site
  have pos : 0 < nonceBits (max squeeze.loss 2) :=
    Nat.clog_pos (by decide) (lt_of_lt_of_le (by decide : 1 < 2) (le_max_right _ _))
  simp [Squeeze.nonce, guard, field, pos.ne']

/-- **A crossing family's term vector is checked and absorbed between its value point and its
gather.**
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
theorem straddle_boundary {family : Spec.StraddleFamily} {records : ℕ}
    (hmem : (family, records) ∈ shape.crossings) :
    ([.draw (.straddleValue family), .check (.valueIdentity family),
      .absorb (.straddleTerms family), .draw (.straddleGather family)] : List Step) <:+:
      shape.steps := by
  unfold steps schedule
  simp only [List.map_append]
  iterate 8 apply List.infix_append_of_infix_left
  apply List.infix_append_of_infix_right
  unfold slotEvents
  rw [List.map_append, List.map_append]
  apply List.infix_append_of_infix_left
  apply List.infix_append_of_infix_left
  unfold slotInputEvents
  rw [List.map_append, List.map_append]
  apply List.infix_append_of_infix_left
  apply List.infix_append_of_infix_right
  have h := (List.singleton_infix_iff (family, records) shape.crossings).mpr hmem
  have hstep := (h.flatMap fun (f, r) =>
    draw (.straddleValue f) (.phase 1) [group (.point (straddleValueWidth f r)) 0] ++
      [.check (.valueIdentity f), .absorb (.straddleTerms f)] ++
      draw (.straddleGather f) (.phase 1)
        (gatherParts [] 3 (shape.finalCrossing = some f))).map Event.step
  refine List.IsInfix.trans ?_ hstep
  by_cases hfinal : shape.finalCrossing = some family <;> cases family <;>
    simp [hfinal, straddleValueWidth, gatherParts, draw, fieldDraw, group, GroupKind.len,
      coordinates, Event.step]

/-- **A product's count is absorbed before its advice check**, and both come before its column
reads.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage/gf.rs::RegisteredProduct::residual` -/
theorem product_boundary {product : Product} {dims : ProductShape}
    (hmem : (product, dims) ∈ shape.products) :
    ([.absorb (.productCount product), .check (.productAdvice product),
      .draw (.productReads product)] : List Step) <:+: shape.steps := by
  unfold steps schedule
  simp only [List.map_append]
  iterate 7 apply List.infix_append_of_infix_left
  apply List.infix_append_of_infix_right
  unfold cycleEvents
  rw [List.map_append, List.map_append, List.map_append]
  apply List.infix_append_of_infix_left
  apply List.infix_append_of_infix_left
  apply List.infix_append_of_infix_right
  have h := (List.singleton_infix_iff (product, dims) shape.products).mpr hmem
  exact (h.flatMap fun (p, d) =>
    [.absorb (.productCount p), .check (.productAdvice p)] ++
      plainLinear (.productReads p) d.reads).map Event.step

/-- **The sparse prologue follows Rust's order**: the phase nonce, the tag, the grind check, the
decoder-input check and the sparse coefficients; with auxiliary coefficients, then the
auxiliary-term check and the auxiliary coefficients.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_batch` -/
theorem prologue_order {front : FrontShape} (hfront : shape.front = some front)
    (hsparse : coordinates front.sparseGroups ≠ 0) :
    ([.phase .sparsePrologue, .absorb .prologueTag, .check .prologueGrind, .check .sparseInputs,
      .draw .sparsePrologue] ++
      (if coordinates front.auxiliaryGroups = 0 then []
      else [.check .auxiliaryTerms, .draw .auxiliaryCoefficients]) : List Step) <:+:
      shape.steps := by
  have hp : coordinates front.prologueGroups ≠ 0 := by
    simp only [FrontShape.prologueGroups, coordinates, List.map_append, List.sum_append]
    unfold coordinates at hsparse
    omega
  unfold steps schedule
  simp only [List.map_append]
  iterate 9 apply List.infix_append_of_infix_left
  apply List.infix_append_of_infix_right
  unfold outerEvents
  simp only [List.map_append]
  iterate 4 apply List.infix_append_of_infix_left
  simp only [hfront, Option.map_some, Option.getD_some, FrontShape.sparseEvents,
    hp, if_false, draw, fieldDraw, List.flatten_cons, List.flatten_nil, List.append_nil,
    hsparse]
  cases ha : front.auxiliary with
  | false => simp [FrontShape.auxiliaryGroups, ha, coordinates, Event.step]
  | true =>
    by_cases hz : coordinates front.auxiliaryGroups = 0 <;>
      simp [hz, Event.step]
    exact ⟨[], [.check .auxiliaryTerms], rfl⟩

private def Exits (stage : Stage) (events : List Event) : Prop :=
  stage ∈ stages events →
    ([.rounds stage, .check (.terminal stage (shape.closure stage)), .absorb (.outputs stage)] :
      List Step) <:+: events.map Event.step

private theorem exits_append {stage : Stage} {a b : List Event}
    (ha : shape.Exits stage a) (hb : shape.Exits stage b) : shape.Exits stage (a ++ b) := by
  intro hm
  rw [stages_append, List.mem_append] at hm
  rw [List.map_append]
  exact hm.elim (fun h => List.infix_append_of_infix_left (ha h))
    (fun h => List.infix_append_of_infix_right (hb h))

private theorem exits_batch {stage : Stage} {pre : List Event} {w : Window}
    (h : stage ∉ stages pre) :
    shape.Exits stage (pre ++ sumcheck w ++ shape.exit w.stage) := by
  intro hm
  simp only [stages_append, h, ReplayShape.exit, Epoch1.exit, stages_check, stages_absorb,
    stages_nil, List.mem_append, List.not_mem_nil, or_false, false_or] at hm
  rw [List.append_assoc, List.map_append]
  apply List.infix_append_of_infix_right
  unfold sumcheck at hm ⊢
  split at hm
  · contradiction
  · rename_i hn
    have he : stage = w.stage := List.mem_singleton.mp hm
    subst stage
    rw [if_neg hn]
    exact ⟨[], [], by simp [ReplayShape.exit, Epoch1.exit, Event.step]⟩

private theorem exits_none {stage : Stage} {events : List Event} (h : stage ∉ stages events) :
    shape.Exits stage events := fun hm => False.elim (h hm)

/-- **Every batch ends with its terminal check under its closure and the absorb of its
outputs**, before the next draw.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal` -/
theorem batch_exit {stage : Stage} (hstage : stage ∈ [Stage.outer, .slots, .cycles, .read, .image,
      .value, .bytecode, .reduction])
    (hwindow : (shape.windowAt stage).isSome) :
    ([.rounds stage, .check (.terminal stage (shape.closure stage)), .absorb (.outputs stage)] :
      List Step) <:+: shape.steps := by
  have hm : stage ∈ stages shape.schedule := by
    obtain ⟨w, hw⟩ := Option.isSome_iff_exists.mp hwindow
    have he : w.stage = stage := by simpa using List.find?_some hw
    exact List.mem_map.mpr ⟨w, List.mem_of_find?_eq_some hw, he⟩
  suffices h : shape.Exits stage shape.schedule from h hm
  have hf : stage ∉ stages shape.frontEvents := by
    obtain ⟨n, hn⟩ := shape.front_stages
    intro h
    have hin := hn.subset h
    cases stage <;> simp at hstage hin
  have hc : stage ≠ .columns := by
    intro he
    subst stage
    simp at hstage
  have hs : stages ((shape.front.map FrontShape.sparseEvents).getD []) = [] := by
    cases h : shape.front <;>
      simp [FrontShape.sparseEvents, draw, stages_append, stages_check, stages_phase, stages_absorb,
        stages_draw, stages_branch, stages_nil]
  have ho : stages ((shape.front.map FrontShape.openingEvents).getD []) = [] := by
    cases h : shape.front <;>
      simp [FrontShape.openingEvents, draw, stages_branch, stages_flatMap, stages_draw, stages_nil,
        flatMap_empty]
  have noCol (w : Window) (h : stage ≠ w.stage) : stage ∉ stages (sumcheck w) :=
    fun hmem => h (List.mem_singleton.mp ((stages_sumcheck w).subset hmem))
  unfold schedule
  refine exits_append shape (exits_append shape (exits_append shape (exits_append shape
    (exits_append shape (exits_append shape (exits_append shape (exits_append shape
    (exits_append shape (exits_append shape (exits_none shape hf) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_) ?_)
    (exits_none shape (by simp [ho]))
  · unfold outerEvents
    apply exits_batch
    simp [plainLinear, draw, stages_append, stages_draw, hs]
  · unfold slotEvents
    apply exits_batch
    simp [slotInputEvents, plainLinear, draw, stages_append, stages_absorb, stages_check,
      stages_flatMap, stages_draw, stages_nil, stages_branch, flatMap_empty]
  · unfold cycleEvents
    refine exits_append shape (exits_append shape (exits_append shape (exits_append shape
      (exits_batch shape ?_) (exits_none shape ?_)) (exits_none shape ?_)) (exits_none shape ?_))
      (exits_none shape ?_)
    all_goals simp [plainLinear, draw, stages_append, stages_absorb, stages_check,
      stages_flatMap, stages_draw, stages_nil, stages_branch, flatMap_empty]
  · unfold readEvents
    apply exits_batch
    simp [plainLinear, draw, stages_append, stages_draw, stages_branch]
  · unfold imageEvents
    split
    · refine exits_append shape (exits_batch shape ?_) (exits_none shape ?_)
      all_goals simp [plainLinear, draw, stages_append, stages_absorb, stages_nil, stages_draw]
    · exact exits_none shape (by simp [stages_nil])
  · unfold valueEvents
    apply exits_batch
    simp [plainLinear, draw, stages_append, stages_draw]
  · unfold bytecodeEvents
    refine exits_append shape (exits_batch shape ?_) (exits_none shape ?_)
    all_goals simp [plainLinear, draw, stages_append, stages_check, stages_flatMap,
      stages_draw, stages_nil, stages_branch, flatMap_empty]
  · unfold reductionEvents
    apply exits_batch
    simp [plainLinear, draw, stages_append, stages_flatMap, stages_draw, flatMap_empty]
  · apply exits_none
    unfold openingEvents
    split
    · simp [plainLinear, draw, stages_append, stages_draw, stages_absorb,
        stages_check, stages_nil, noCol, hc]
    · simp [draw, stages_append, stages_draw]

/-- **Growth defers the family residual to the column endpoint.** The cycle reduction's
terminal check does not check the equation; the column opening absorbs its 128 partials and then
checks the endpoint, and no other batch defers. Even a zero-round reduction still checks
its terminal and absorbs its outputs.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::FamilyMember::closure`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::verify_stream` -/
theorem deferred_closure (hgrows : shape.grows) :
    ((if shape.logT = 0 then [] else [.rounds .reduction]) ++
      [.check (.terminal .reduction .deferred), .absorb (.outputs .reduction)] : List Step) <:+: shape.steps ∧
    ([.rounds .columns, .absorb .columnPartials, .check .columnEndpoint] : List Step) <:+:
      shape.steps ∧
    ∀ stage, stage ≠ .reduction → shape.closure stage = .checked := by
  refine ⟨?_, ?_, fun stage h => by simp [closure, h]⟩
  · unfold steps schedule
    simp only [List.map_append]
    iterate 2 apply List.infix_append_of_infix_left
    apply List.infix_append_of_infix_right
    unfold reductionEvents
    simp only [List.map_append, List.append_assoc]
    iterate 3 apply List.infix_append_of_infix_right
    cases hf : shape.familyReduction <;>
      simp only [sumcheck, List.isEmpty_iff, ← List.length_eq_zero_iff, hostedDegrees,
        List.length_ofFn, Bool.false_eq_true, if_false, if_true, List.foldr_cons,
        List.foldr_nil, List.length_replicate, max_self, ReplayShape.exit, Epoch1.exit,
        closure, hgrows, and_self, List.map_cons, List.map_nil, Event.step] <;>
      split <;> simp [Event.step]
  · unfold steps schedule
    simp only [List.map_append]
    apply List.infix_append_of_infix_left
    apply List.infix_append_of_infix_right
    rw [openingEvents, if_pos hgrows]
    simp only [List.map_append, List.append_assoc]
    iterate 2 apply List.infix_append_of_infix_right
    have h : 8 + shape.logCommittedSheets ≠ 0 := by omega
    simp only [sumcheck, List.isEmpty_iff, ← List.length_eq_zero_iff, hostedDegrees,
      List.length_ofFn, List.foldr_nil, h, if_false]
    simp [Event.step]

/-- **A public program checks its halt before any bytecode coefficient**: the halt check comes
right after the value batch's outputs, before the bytecode challenges.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::draw_host_challenges` -/
theorem public_halt (hpublic : shape.committed = false) :
    ([.absorb (.outputs .value), .check .publicHalt, .draw (.challenges .bytecode)] :
      List Step) <:+: shape.steps := by
  have hpos : shape.bytecodeChallenges ≠ 0 := by
    unfold bytecodeChallenges
    omega
  have hd : (plainLinear (.challenges .bytecode) shape.bytecodeChallenges).map Event.step =
      [.draw (.challenges .bytecode)] := by
    simp [plainLinear, draw, fieldDraw, group, GroupKind.len, coordinates, hpos, Event.step]
  unfold steps schedule
  simp only [List.map_append]
  iterate 3 apply List.infix_append_of_infix_left
  rw [List.append_assoc]
  apply List.infix_append_of_infix_right
  simp only [valueEvents, bytecodeEvents, hpublic, Bool.false_eq_true, if_false,
    ReplayShape.exit, Epoch1.exit, List.map_append, hd, List.map_cons, List.map_nil,
    Event.step, List.append_assoc, List.cons_append, List.nil_append]
  iterate 3 apply List.infix_append_of_infix_right
  apply List.infix_cons
  exact List.prefix_append _ _ |>.isInfix

/-- With gathers, the slot stage absorbs the native exit, and with crossings the memory exit,
after its six prefix rounds.
`crates/binary-jolt-verifier/src/sumcheck/stream.rs::reduce_prefix` -/
theorem slot_exits (hpending : shape.pending) :
    ∃ window, shape.windowAt .slots = some window ∧
      window.exits = [(6, .slotExit :: if shape.crossings.isEmpty then [] else [.slotMemory])] := by
  let w : Window := ⟨.slots, .binary, 17, 2, [], if shape.pending then List.replicate 6 2 else [],
    if shape.pending then [(6, .slotExit :: if shape.crossings.isEmpty then [] else [.slotMemory])]
    else []⟩
  have hh : Event.rounds w ∈ sumcheck w := by
    simp only [sumcheck, List.isEmpty_iff, ← List.length_eq_zero_iff, hostedDegrees,
      List.length_ofFn, w, List.foldr_nil, OfNat.ofNat_ne_zero, if_false, List.mem_singleton]
  refine ⟨w, shape.windowAt_of_mem (w := w) ?_, by simp [w, hpending]⟩
  simp only [schedule, slotEvents, List.mem_append]
  iterate 8 apply Or.inl
  exact Or.inr (Or.inl (Or.inr hh))

end ReplayShape

/-- **The selected modulus is the one the prime source admits**: the fixed prime of a fixed
plan, and an odd value of the interval $[L, U)$ of a sampled plan.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::fq_grind` -/
theorem FrontShape.selected_admitted (front : FrontShape) :
    match front.plan.prime with
    | .fixed => front.selected = Integer.fixedPrimeAt front.plan.rank
    | .sampled choice =>
      Integer.modulusLowAt front.plan.rank choice ≤ front.selected ∧
        front.selected < Integer.modulusHighAt front.plan.rank ∧ front.selected % 2 = 1 := by
  cases hp : front.plan.prime with
  | fixed => simp [FrontShape.selected, hp]
  | sampled choice =>
    have bounds : ∀ (r : Fin 12) (c : Fin 5),
        Integer.modulusLowAt r c % 2 = 0 ∧
        Integer.modulusLowAt r c + 2 ≤ Integer.modulusHighAt r := by decide
    obtain ⟨heven, hwidth⟩ := bounds front.plan.rank choice
    have hpos : 0 < FrontShape.oddCount front.plan.rank choice := by
      unfold FrontShape.oddCount
      omega
    have hoffset := Nat.mod_lt front.sampler.offset hpos
    simp only [FrontShape.selected, hp]
    unfold FrontShape.oddCount at hoffset ⊢
    omega

end BinaryJoltQed.Piop.Ledger.Epoch1
