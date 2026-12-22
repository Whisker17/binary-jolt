import BinaryJoltQed.Piop.Composition.Proofs.Reduction.AdmittedShape

/-!
# Ordered public ledger of an epoch-1 execution

A shape fixes every node identifier and price, in order. The sampled modulus can
change the field of a round and its nonce. Raw sampler work, auxiliary commitment
samples and WHIR opening draws can also vary. None of these choices changes the
projected list. The direct opening contributes no nodes, while the deferred one
keeps both coefficient draws and every column round.

`Configured.publicNodes_eq` and `Configured.publicError_eq` compare this list and
its sum with any admitted replay. They make no identification of protocol trees,
challenge carriers or local verifier errors.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open scoped ENNReal
open Ledger Ledger.Epoch1
open CrossingRegistration
open CrossingRegistration.AdmittedShape (Auxiliary frontOf dimension bridgeOf windows unreserved)

namespace PublicLedger

/-- A nonempty sampler run contributes one projection, regardless of rejected
candidates and range retries. A fixed plan makes no sampler draw.
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::sample`,
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::arithmetic_rows` -/
theorem sampler_nodes (f : FrontShape) :
    f.primeEvents.flatMap Event.nodes =
      match f.plan.prime with
      | .fixed => []
      | .sampled choice =>
        [⟨.draw .primeSampler 0, .primeSample f.plan.rank choice f.layout.logBound⟩] := by
  have pos : f.primeDraws ≠ 0 := by unfold FrontShape.primeDraws; omega
  cases hp : f.plan.prime <;>
    simp [FrontShape.primeEvents, hp, Event.nodes, Squeeze.nodes, Guard.priced,
      group_coordinates, GroupKind.len, pos, Field.price]

private theorem prime_draw (site : Site) (lower : ℕ+) (q : ℕ)
    (parts : List (List ChallengeGroup)) :
    (fieldDraw site (.prime lower q) (.phase 1) parts).flatMap Event.nodes =
      if coordinates parts.flatten = 0 then [] else
        (parts.filter (coordinates · ≠ 0)).zipIdx.map fun (part, index) =>
          (⟨.draw site index, .prime lower (phaseLoss part)⟩ : Ledger.Epoch1.Node) := by
  by_cases h : coordinates parts.flatten = 0 <;>
    simp only [fieldDraw, h, ↓reduceIte, List.flatMap_cons, List.flatMap_nil, List.append_nil,
      Event.nodes, Squeeze.nodes, Guard.priced, Bool.not_true, Bool.false_eq_true, Field.price]

private theorem quadratic_degrees (stage : Stage) (field : Ledger.Epoch1.Field) (n : ℕ) :
    (⟨stage, field, n, 2, [], [], []⟩ : Ledger.Epoch1.Window).degrees =
      List.replicate n 2 := by
  simp only [Window.degrees, List.getD_nil, Nat.max_zero]
  rw [List.zipIdx_map_fst]
  simp [hostedDegrees, Hosted.paddedDegree, List.ofFn_const]

private theorem prime_rounds (stage : Stage) (lower : ℕ+) (q n : ℕ) :
    (sumcheck ⟨stage, .prime lower q, n, 2, [], [], []⟩).flatMap Event.nodes =
      if n = 0 then [] else
        (List.replicate n 2).zipIdx.map fun (degree, index) =>
          (⟨.round stage index, .prime lower degree⟩ : Ledger.Epoch1.Node) := by
  by_cases h : n = 0 <;>
    simp only [rounds_native, h, ↓reduceIte, List.flatMap_cons, List.flatMap_nil,
      List.append_nil, Event.nodes, Window.nodes, quadratic_degrees, Field.price]

/-- Neither the two arithmetic draws nor either window uses the selected
modulus in its price. Zero-width parts are filtered before indexing. -/
theorem arithmetic_nodes (s : Spec.Epoch1.Shape) (p : Spec.BitzPlan) (a b : Auxiliary) :
    (frontOf s a p).arithmeticEvents.flatMap Event.nodes =
      (frontOf s b p).arithmeticEvents.flatMap Event.nodes := by
  simp only [FrontShape.arithmeticEvents, FrontShape.field, List.flatMap_append,
    prime_draw, prime_rounds]
  rfl

private theorem unpriced (g : Guard) (h : g.priced = false) (site : Site)
    (parts : List (List ChallengeGroup)) : (draw site g parts).flatMap Event.nodes = [] := by
  unfold draw fieldDraw
  split <;> simp [Event.nodes, Squeeze.nodes, h]

theorem commit_nodes (f : FrontShape) :
    f.auxiliaryCommitEvents.flatMap Event.nodes = [] := by
  unfold FrontShape.auxiliaryCommitEvents
  split
  · simp only [List.flatMap_append, unpriced .opening rfl, List.flatMap_cons,
      List.flatMap_nil, Event.nodes, List.nil_append]
  · rfl

/-- Coverage is charged at the preceding phase, even when both covered
vectors are present. No second charge is inserted at either squeeze.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows` -/
theorem sparse_nodes (f : FrontShape) :
    f.sparseEvents.flatMap Event.nodes =
      if coordinates f.prologueGroups = 0 then []
      else [⟨.draw .sparsePrologue 0, .binary (phaseLoss f.prologueGroups)⟩] := by
  have tail :
      (if f.auxiliary then
        Event.check .auxiliaryTerms :: draw .auxiliaryCoefficients .covered [f.auxiliaryGroups]
      else []).flatMap Event.nodes = [] := by
    split
    · simp only [List.flatMap_cons, unpriced .covered rfl, Event.nodes, List.nil_append]
    · rfl
  by_cases h : coordinates f.prologueGroups = 0 <;>
    simp only [FrontShape.sparseEvents, h, ↓reduceIte, List.flatMap_append, tail,
      unpriced .covered rfl, List.flatMap_cons, List.flatMap_nil, Event.nodes,
      List.nil_append, List.append_nil]

/-- Auxiliary WHIR rows occur after the main opening, outside the PIOP sum.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
theorem whir_nodes (f : FrontShape) :
    f.openingEvents.flatMap Event.nodes = [] := by
  unfold FrontShape.openingEvents
  split
  · generalize f.opening = xs
    induction xs with
    | nil => rfl
    | cons x xs ih =>
      rw [List.flatMap_cons, List.flatMap_append, unpriced (.whir x.bits) rfl, ih,
        List.nil_append]
  · rfl

theorem front_nodes (s : Spec.Epoch1.Shape) (p : Spec.BitzPlan) (a b : Auxiliary) :
    (frontOf s a p).events.flatMap Event.nodes = (frontOf s b p).events.flatMap Event.nodes := by
  simp only [FrontShape.events, List.flatMap_append, sampler_nodes, commit_nodes,
    arithmetic_nodes s p a b]
  rfl

private theorem linear_node (site : Site) (n : ℕ) (pos : n ≠ 0) :
    (plainLinear site n).flatMap Event.nodes = [⟨.draw site 0, .binary 1⟩] := by
  simp [plainLinear, draw, fieldDraw, group, GroupKind.len, coordinates, pos, Event.nodes,
    Squeeze.nodes, Guard.priced, Field.price, phaseLoss, GroupKind.loss, relationBit]

/-- The direct sheet fold and late point belong to the opening analysis. A
deferred endpoint retains the column vector, scale, and indexed quadratic rounds.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::verify_stream`,
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
theorem opening_nodes (r : ReplayShape) :
    r.openingEvents.flatMap Event.nodes =
      if r.grows then
        ([⟨.draw (.challenges .columns) 0, .binary 1⟩,
          ⟨.draw (.batching .columns) 0, .binary 1⟩] : List Ledger.Epoch1.Node) ++
          ((List.replicate (8 + r.logCommittedSheets) 2).zipIdx.map fun (degree, index) =>
            (⟨.round .columns index, .binary degree⟩ : Ledger.Epoch1.Node))
      else [] := by
  cases growth : r.grows with
  | false =>
    simp only [ReplayShape.openingEvents, growth, Bool.false_eq_true, ite_false,
      List.flatMap_append, unpriced .opening rfl, List.nil_append]
  | true =>
    have cols : r.traceColumns ≠ 0 := by unfold ReplayShape.traceColumns; positivity
    have size : 8 + r.logCommittedSheets ≠ 0 := by omega
    simp only [ReplayShape.openingEvents, growth, ite_true, List.flatMap_append,
      linear_node (.challenges .columns) r.traceColumns cols,
      linear_node (.batching .columns) 1 (by decide), rounds_native, size, ite_false,
      List.flatMap_cons, List.flatMap_nil, Event.nodes, Window.nodes, quadratic_degrees,
      Field.price, List.nil_append, List.append_nil, List.cons_append]

private theorem no_auxiliary_tail (r : ReplayShape) :
    ((r.front.map FrontShape.openingEvents).getD []).flatMap Event.nodes = [] := by
  cases r.front with
  | none => rfl
  | some f => exact whir_nodes f

/-- The segments between the BitZ front and the auxiliary opening, retaining
the shared pointer phase and the entire trace opening. -/
def body (r : ReplayShape) : List Event :=
  r.outerEvents ++ r.slotEvents ++ r.cycleEvents ++ r.readEvents ++ r.imageEvents ++
    r.valueEvents ++ r.bytecodeEvents ++ r.reductionEvents ++ r.openingEvents

theorem nodes_split (r : ReplayShape) :
    r.nodes = r.frontEvents.flatMap Event.nodes ++ (body r).flatMap Event.nodes := by
  simp only [ReplayShape.nodes, ReplayShape.schedule, body, List.flatMap_append,
    no_auxiliary_tail, List.append_nil, List.append_assoc]

private theorem reserved_body (r : ReplayShape) (bridge : BridgePlan)
    (s : Spec.Epoch1.Shape) (p : Spec.BitzPlan) (a b : Auxiliary) :
    body { r with m := .reserved bridge (frontOf s a p) } =
      body { r with m := .reserved bridge (frontOf s b p) } := by
  have outer : ({ r with m := .reserved bridge (frontOf s a p) } : ReplayShape).outerEvents =
      ({ r with m := .reserved bridge (frontOf s b p) } : ReplayShape).outerEvents := by
    simp only [ReplayShape.outerEvents, ReplayShape.outerMembers, ReplayShape.front,
      Option.map_some, Option.getD_some]
    rfl
  unfold body
  rw [outer]
  rfl

private theorem reserved_nodes (r : ReplayShape) (bridge : BridgePlan)
    (s : Spec.Epoch1.Shape) (p : Spec.BitzPlan) (a b : Auxiliary) :
    ({ r with m := .reserved bridge (frontOf s a p) } : ReplayShape).nodes =
      ({ r with m := .reserved bridge (frontOf s b p) } : ReplayShape).nodes := by
  rw [nodes_split, nodes_split, reserved_body r bridge s p a b]
  exact congrArg₂ List.append (front_nodes s p a b) rfl

variable {s : Spec.Epoch1.Shape}

/-- All auxiliary inputs may vary together. The selected bridge depends on
the reserved layout, including in the reserved but idle case. -/
theorem nodes_auxiliary (i : Spec.Epoch1.Instance s) (a b : Auxiliary) :
    (AdmittedShape.replay i a).nodes = (AdmittedShape.replay i b).nodes := by
  let atTable := fun m : MTable => ({ AdmittedShape.replay i a with m := m } : ReplayShape).nodes
  change atTable (AdmittedShape.replay i a).m = atTable (AdmittedShape.replay i b).m
  rcases Nat.eq_zero_or_pos (Full.Epoch1.familyCapacity s.records .integerM) with h | h
  · rw [(unreserved i a h).2.2.2.1, (unreserved i b h).2.2.2.1]
  · obtain ⟨_, x, p, hx, hp, _, _, _, ha, _⟩ := AdmittedShape.reserved i a h
    obtain ⟨_, y, q, hy, hq, _, _, _, hb, _⟩ := AdmittedShape.reserved i b h
    have hxy : x = y := Option.some.inj (hx.symm.trans hy)
    have hpq : p = q := Option.some.inj (hp.symm.trans hq)
    subst y
    subst q
    rw [ha, hb]
    exact reserved_nodes (AdmittedShape.replay i a) (bridgeOf (windows i x p)) s p a b

private theorem public_image (r : ReplayShape) (off : r.committed = false) (n : ℕ) :
    ({ r with logImageWords := n } : ReplayShape).nodes = r.nodes := by
  have image : ({ r with logImageWords := n } : ReplayShape).imageEvents = r.imageEvents := by
    simp only [ReplayShape.imageEvents, off, Bool.false_eq_true, ite_false]
  simp only [nodes_split, body, image]
  rfl

/-- The PC does not enter the live counts, the reservation dimensions or
the crossing census. The one program-dependent width is behind the inactive
committed-image branch.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
theorem nodes_instance (i j : Spec.Epoch1.Instance s) (a : Auxiliary) :
    (AdmittedShape.replay i a).nodes = (AdmittedShape.replay j a).nodes := by
  have frame : AdmittedShape.replay i a =
      { AdmittedShape.replay j a with logImageWords := i.statement.program.logImageWords } := by
    rfl
  rw [frame]
  exact public_image (AdmittedShape.replay j a) rfl _

theorem nodes_eq (i j : Spec.Epoch1.Instance s) (a b : Auxiliary) :
    (AdmittedShape.replay i a).nodes = (AdmittedShape.replay j b).nodes :=
  (nodes_auxiliary i a b).trans (nodes_instance i j b)

open Reduce.Ports.Epoch1 (Geometry RecordRead fieldPlan crossingClaims crossingClaimCount
  CrossingClaim)

private theorem crossing_positive (g : Geometry) (f : Straddle.Family)
    (occupied : g.ports.occupied f = true) : crossingClaimCount g ≠ 0 := by
  have padding : (RecordRead.cyclePadding : RecordRead g f).alias ∈ fieldPlan g f := by
    unfold fieldPlan
    apply List.mem_eraseDups.mpr
    apply List.mem_map_of_mem
    exact List.mem_append.mpr (.inl (List.mem_append.mpr (.inr List.mem_cons_self)))
  let k : Fin (fieldPlan g f).length := ⟨0, List.length_pos_of_mem padding⟩
  have member : f ∈ Reduce.Ports.occupiedFamilies g.ports :=
    List.mem_filter.mpr ⟨by cases f <;> simp, occupied⟩
  have claim : CrossingClaim.field (geometry := g) f k ∈ crossingClaims g := by
    unfold crossingClaims
    exact List.mem_append.mpr (.inr (List.mem_flatMap.mpr
      ⟨f, member, List.mem_ofFn.mpr ⟨k, rfl⟩⟩))
  exact (List.length_pos_of_mem claim).ne'

private theorem crossing_present (g : Geometry) :
    (g.ports.occupied .load || g.ports.occupied .store) =
      decide (crossingClaimCount g ≠ 0) := by
  cases hl : g.ports.occupied .load with
  | true => simp [crossing_positive g .load hl]
  | false =>
    cases hs : g.ports.occupied .store with
    | true => simp [crossing_positive g .store hs]
    | false => simp [crossingClaimCount, crossingClaims, Reduce.Ports.occupiedFamilies, hl, hs]

private theorem integer_present (i : Spec.Epoch1.Instance s) (a : Auxiliary) :
    (AdmittedShape.replay i a).reserved.isSome =
      decide ((AdmittedShape.replay i a).families.integer ≠ 0) := by
  rcases Nat.eq_zero_or_pos (Full.Epoch1.familyCapacity s.records .integerM) with h | h
  · obtain ⟨_, _, _, _, absent, _, count⟩ := unreserved i a h
    simp only [absent, count]
    rfl
  · obtain ⟨_, x, p, _, _, _, _, _, _, present, count, _⟩ := AdmittedShape.reserved i a h
    have pos : (windows i x p).mirrors + 1 + (windows i x p).advice ≠ 0 := by omega
    simp only [present, count, Option.isSome_some, decide_eq_true pos]

/-- Even an idle reserved table supplies family claims. For crossings the
cycle padding field survives aliasing, including for a single physical rank. -/
theorem family_present (i : Spec.Epoch1.Instance s) (a : Auxiliary) :
    (AdmittedShape.replay i a).familyReduction =
      decide ((AdmittedShape.replay i a).families.integer +
        crossingClaimCount (.ofPlaced i.frame) ≠ 0) := by
  have crossing : (!(AdmittedShape.replay i a).crossings.isEmpty) =
      decide (crossingClaimCount (.ofPlaced i.frame) ≠ 0) := by
    rw [← crossing_present]
    change (!(((dimension i.frame .load).map (Spec.StraddleFamily.load, ·)).toList ++
      ((dimension i.frame .store).map (Spec.StraddleFamily.store, ·)).toList).isEmpty) =
      ((portGeometry i.frame).occupied .load || (portGeometry i.frame).occupied .store)
    unfold dimension
    cases (portGeometry i.frame).occupied .load <;>
      cases (portGeometry i.frame).occupied .store <;> rfl
  have products : (AdmittedShape.replay i a).products = [] := rfl
  rw [ReplayShape.familyReduction, products, integer_present, crossing]
  by_cases hm : (AdmittedShape.replay i a).families.integer = 0 <;>
    by_cases hc : crossingClaimCount (.ofPlaced i.frame) = 0 <;>
      simp [Nat.add_eq_zero_iff, hm, hc]

/-- Agreement with the final window test at the selected commitment height.
The native columns fit in one sheet by placement admission.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::FamilyMember::closure` -/
theorem deferred_eq (i : Spec.Epoch1.Instance s) (a : Auxiliary) (w : NativeWindows)
    (trace : w.traceSheets = 0) (committed : w.sheets = s.placement.logSheets) :
    w.deferred ((AdmittedShape.replay i a).families.integer + crossingClaimCount (.ofPlaced i.frame)) =
      (AdmittedShape.replay i a).grows := by
  have native : (AdmittedShape.replay i a).logSheets = 0 := by
    change s.placement.nativeLogSheets s.logKBytecode s.logKRam.toNat = 0
    apply Nat.eq_zero_of_le_zero
    apply Nat.clog_le_of_le_pow
    have fits : Protocol.Layout.Admissible (s.placement.widths s.logKBytecode s.logKRam.toNat) :=
      i.placement.2.1.2.1
    unfold Protocol.Layout.Admissible Protocol.Layout.width at fits
    omega
  have sheets : (AdmittedShape.replay i a).logCommittedSheets = s.placement.logSheets := rfl
  rw [NativeWindows.deferred, ReplayShape.grows, family_present, native, sheets, trace, committed]
  generalize (AdmittedShape.replay i a).families.integer +
    crossingClaimCount (.ofPlaced i.frame) = count
  cases count <;> simp

end PublicLedger

namespace Configured

open Classical in
/-- On an inhabited shape choose a representative solely to project the ledger.
Zero auxiliary metadata is an index, with no assertion of sampler acceptance. -/
def publicNodes (s : Spec.Epoch1.Shape) : List Ledger.Epoch1.Node :=
  if h : Nonempty (Spec.Epoch1.Instance s) then
    (AdmittedShape.replay (Classical.choice h) ⟨⟨0, 0⟩, 0, []⟩).nodes
  else []

/-- The sum over ordered positions, retaining repeated prices at distinct sites. -/
def publicError (s : Spec.Epoch1.Shape) : ℝ≥0∞ :=
  ((publicNodes s).map (·.price.error)).sum

variable {s : Spec.Epoch1.Shape}

theorem publicNodes_eq (i : Spec.Epoch1.Instance s) (a : Auxiliary) :
    publicNodes s = (AdmittedShape.replay i a).nodes := by
  rw [publicNodes, dite_eq_left (show Nonempty (Spec.Epoch1.Instance s) from ⟨i⟩)]
  exact PublicLedger.nodes_eq _ i _ a

theorem publicError_eq (i : Spec.Epoch1.Instance s) (a : Auxiliary) :
    publicError s = (AdmittedShape.replay i a).ledgerError := by
  rw [publicError, publicNodes_eq i a, ReplayShape.ledgerError]

theorem publicNodes_empty (h : ¬ Nonempty (Spec.Epoch1.Instance s)) :
    publicNodes s = [] := by
  rw [publicNodes, dite_eq_right h]

theorem publicError_empty (h : ¬ Nonempty (Spec.Epoch1.Instance s)) :
    publicError s = 0 := by
  rw [publicError, publicNodes_empty h, List.map_nil, List.sum_nil]

theorem publicNodes_nodup (s : Spec.Epoch1.Shape) :
    ((publicNodes s).map (·.id)).Nodup := by
  by_cases h : Nonempty (Spec.Epoch1.Instance s)
  · obtain ⟨i⟩ := h
    rw [publicNodes_eq i ⟨⟨0, 0⟩, 0, []⟩]
    exact ReplayShape.node_ids_nodup _
  · simp [publicNodes_empty h]

end Configured

end BinaryJoltQed.Piop.Composition.Epoch1
