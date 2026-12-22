import BinaryJoltQed.Piop.Ledger.Defs.Epoch1.Prices

/-!
# Unique identifiers for replay events

The site order bounds both the sites at which the verifier draws and the sites that have ledger
nodes. A phase can pay for more than one draw. The second list therefore includes the phase entry
and omits the covered draws. Opening draws have no ledger nodes.
-/

namespace BinaryJoltQed.Piop.Ledger.Epoch1.ReplayShape

open scoped List

variable (shape : ReplayShape)

private def siteTag (charged : Bool) : Event → Option Site
  | .squeeze s => if charged && !s.guard.priced then none else some s.site
  | .phase i _ => if charged then some i else none
  | _ => none

private def Within (c : Bool) (es : List Event) (xs : List Site) : Prop :=
  es.filterMap (siteTag c) <+ xs

private theorem Within.append {c : Bool} {es fs : List Event} {xs ys : List Site}
    (h : Within c es xs) (k : Within c fs ys) : Within c (es ++ fs) (xs ++ ys) := by
  unfold Within
  rw [List.filterMap_append]
  exact List.Sublist.append h k

private theorem Within.right {c : Bool} {es fs : List Event} {xs : List Site}
    (h : Within c es xs) (k : Within c fs []) : Within c (es ++ fs) xs := by
  simpa only [List.append_nil] using h.append k

private theorem Within.branch {c : Bool} {es fs : List Event} {xs ys : List Site}
    (p : Prop) [Decidable p] (h : Within c es xs) (k : Within c fs ys) :
    Within c (if p then es else fs) (xs ++ ys) := by
  split
  · exact List.sublist_append_of_sublist_left h
  · exact List.sublist_append_of_sublist_right k

private theorem Within.optional {α : Type} {c : Bool} {xs : List Site} (o : Option α)
    (f : α → List Event) (h : ∀ x, Within c (f x) xs) : Within c (o.toList.flatMap f) xs := by
  cases o with
  | none => exact List.nil_sublist _
  | some x => simpa using h x

private theorem Within.draws (c : Bool) (i : Site) (f : Field) (g : Guard)
    (ps : List (List ChallengeGroup)) (sh : List (Subdraw × ℕ)) :
    Within c (fieldDraw i f g ps sh) [i] := by
  unfold fieldDraw
  split
  · exact List.nil_sublist _
  · unfold Within
    cases c <;> cases hp : g.priced <;> simp [siteTag, hp]

private theorem Within.rounds (c : Bool) (w : Window) : Within c (sumcheck w) [] := by
  unfold sumcheck
  split <;> exact List.Sublist.refl _

private theorem Within.check {c : Bool} {es : List Event} {xs : List Site} (a : Check)
    (h : Within c es xs) : Within c (.check a :: es) xs := h

private theorem Within.absorb {c : Bool} {es : List Event} {xs : List Site} (a : Absorb)
    (h : Within c es xs) : Within c (.absorb a :: es) xs := h

private theorem Within.empty (c : Bool) : Within c [] [] := List.Sublist.refl _

private theorem Within.layers {c : Bool} {es : ℕ → List Event}
    (h : ∀ i, Within c (es i) [.exponentChild i]) (n : ℕ) :
    Within c ((List.range n).flatMap es) ((List.range n).map Site.exponentChild) := by
  generalize List.range n = xs
  induction xs with
  | nil => exact Within.empty _
  | cons i xs ih => exact (h i).append ih

private def frontOrder (n : ℕ) : List Site :=
  [.primeSampler, .fqJoint, .fqLambda, .auxiliarySamples, .exponentColumn, .exponentSlot] ++
    (List.range n).map Site.exponentChild ++ [.combination]

private theorem front_within (c : Bool) : ∃ n, Within c shape.frontEvents (frontOrder n) := by
  cases hm : shape.m with
  | absent | empty =>
    refine ⟨0, ?_⟩
    simp [frontEvents, hm, Within, siteTag, List.filterMap_cons]
  | reserved bridge fr =>
    have hp : Within c fr.primeEvents [.primeSampler] := by
      cases h : fr.plan.prime <;> cases c <;>
        simp [Within, FrontShape.primeEvents, h, siteTag, Guard.priced, List.filterMap_cons]
    have ha : Within c fr.arithmeticEvents [.fqJoint, .fqLambda] := by
      unfold FrontShape.arithmeticEvents
      exact (((((Within.draws _ _ _ _ _ _).append (Within.rounds _ _)).append
        (Within.absorb _ (Within.check _ (Within.empty _)))).append
        (Within.draws _ _ _ _ _ _)).append (Within.rounds _ _)).append
        (Within.absorb _ (Within.check _ (Within.empty _)))
    have hu : Within c fr.auxiliaryCommitEvents [.auxiliarySamples] := by
      unfold FrontShape.auxiliaryCommitEvents draw
      split
      · exact ((Within.check _ (Within.absorb _ (Within.empty _))).append
          (Within.draws _ _ _ _ _ _)).append (Within.absorb _ (Within.empty _))
      · exact List.nil_sublist _
    simp only [frontEvents, hm, FrontShape.events]
    cases he : fr.plan.toExponentSchedule with
    | none =>
      refine ⟨0, ?_⟩
      rw [FrontShape.exponentEvents, he]
      exact ((hp.append ha).append hu).append
        (show Within c [] [.exponentColumn, .exponentSlot, .combination] from List.nil_sublist _)
    | some ex =>
      refine ⟨ex.layerCount, ?_⟩
      simp only [FrontShape.exponentEvents, he, Option.toList_some, List.flatMap_cons,
        List.flatMap_nil, List.append_nil, draw]
      have hx : Within c (if 0 < ex.nonterminalCount then [.absorb .exponentRoots] else []) [] := by
        split <;> exact List.Sublist.refl _
      refine Within.append (ys := ([.exponentColumn, .exponentSlot] ++
        (List.range ex.layerCount).map Site.exponentChild ++ [.combination]))
        ((hp.append ha).append hu) ?_
      refine Within.right ?_
        (Within.absorb _ (Within.check _ (Within.empty _)))
      refine Within.append ?_ (Within.draws _ _ _ _ _ _)
      refine Within.right ?_
        (Within.absorb _ (Within.check _ (Within.check _ (Within.empty _))))
      refine Within.append ?_ (Within.layers ?_ ex.layerCount)
      · exact ((((Within.check _ (Within.absorb _ (Within.empty _))).append
          (Within.draws _ _ _ _ _ _)).append hx).append (Within.draws _ _ _ _ _ _))
      · intro i
        exact ((Within.rounds _ _).append (Within.absorb _ (Within.check _ (Within.empty _)))).append
          (Within.draws _ _ _ _ _ _)

private theorem sparse_within (c : Bool) :
    Within c ((shape.front.map FrontShape.sparseEvents).getD [])
      [.sparsePrologue, .auxiliaryCoefficients] := by
  cases shape.front with
  | none => exact List.nil_sublist _
  | some fr =>
    cases c <;> cases h : fr.auxiliary <;>
      simp [Within, FrontShape.sparseEvents, h, draw, fieldDraw, siteTag, Guard.priced, List.filterMap_cons]
    all_goals split_ifs <;> simp [siteTag, Guard.priced, List.filterMap_cons]

private theorem opening_within (c : Bool)
    (h : c = false → ∀ fr ∈ shape.front, (fr.opening.map WhirDraw.site).Nodup) :
    ∃ whir : List WhirSite, whir.Nodup ∧
      Within c ((shape.front.map FrontShape.openingEvents).getD [])
        (whir.map Site.auxiliaryOpening) := by
  cases hf : shape.front with
  | none => exact ⟨[], by simp, Within.empty _⟩
  | some fr =>
    cases ha : fr.auxiliary with
    | false => exact ⟨[], by simp, by simp [Within, FrontShape.openingEvents, ha]⟩
    | true =>
      simp only [Option.map_some, Option.getD_some, FrontShape.openingEvents, ha, if_true, draw]
      cases c with
      | true =>
        refine ⟨[], by simp, ?_⟩
        simp only [Within, List.filterMap_flatMap, List.map_nil]
        suffices he : ∀ w : WhirDraw, (fieldDraw (.auxiliaryOpening w.site) .binary (.whir w.bits)
            [group (.linear w.coordinates.val) 0]).filterMap (siteTag true) = [] by
          simp [he, List.flatMap_eq_nil_iff]
        intro w
        unfold fieldDraw
        split <;> rfl
      | false =>
        refine ⟨_, h rfl fr hf, ?_⟩
        generalize fr.opening = xs
        induction xs with
        | nil => exact Within.empty _
        | cons w xs ih => exact (Within.draws _ _ _ _ _ _).append ih

private theorem branch_flatMap {α : Type} (p : Prop) [Decidable p] (a b : List α)
    (f : α → List Event) :
    (if p then a else b).flatMap f = if p then a.flatMap f else b.flatMap f := by split <;> rfl

private theorem tag_finish {c : Bool} {es fs gs : List Event} {n : ℕ} {whir : List WhirSite}
    {xs : List Site} (he : Within c es (frontOrder n)) (hg : Within c gs (whir.map Site.auxiliaryOpening))
    (hw : whir.Nodup) (hf : Within c fs xs) (hx : xs.Nodup)
    (ha : ∀ i, Site.auxiliaryOpening i ∉ xs)
    (hb : ∀ n, List.Disjoint (frontOrder n) xs) :
    ((es ++ fs ++ gs).filterMap (siteTag c)).Nodup := by
  refine List.Nodup.sublist ((he.append hf).append hg) ?_
  have hi : Function.Injective Site.exponentChild := fun _ _ h => by simpa using h
  have hj : Function.Injective Site.auxiliaryOpening := fun _ _ h => by simpa using h
  have hn : (frontOrder n).Nodup := by
    simp [frontOrder, List.nodup_append, List.nodup_range.map hi]
  rw [List.nodup_append', List.nodup_append']
  refine ⟨⟨hn, hx, hb _⟩, hw.map hj, ?_⟩
  intro i h1 h2
  obtain ⟨j, _, rfl⟩ := List.mem_map.mp h2
  simpa [frontOrder, ha] using h1

private theorem flatMap_one {α : Type} (x : α) (f : α → List Event) :
    [x].flatMap f = f x := by simp

private theorem outer_block (c : Bool) :
    Within c shape.outerEvents
      ([Site.sparsePrologue, .auxiliaryCoefficients] ++ [Site.f2] ++ [Site.batching .outer] ++ (@List.nil Site) ++ (@List.nil Site)) := by
  simp only [outerEvents, plainLinear, draw, ReplayShape.exit, Epoch1.exit]
  exact (((((shape.sparse_within c).append (Within.draws _ _ _ _ _ _)).append (Within.draws _
        _ _ _ _ _)).append (Within.rounds _ _)).append (Within.check _ (Within.absorb _
        (Within.empty _))))

private theorem slot_block (c : Bool) :
    Within c shape.slotEvents
      (([Site.membership] ++ [Site.gather]) ++ ([Site.binaryGather .gf] ++ [Site.binaryGather .cl]) ++
      (([Site.straddleValue .load] ++ (@List.nil Site) ++ [Site.straddleGather .load]) ++ ([Site.straddleValue .store] ++
      (@List.nil Site) ++ [Site.straddleGather .store])) ++ ((@List.nil Site) ++ ([Site.slotLanes] ++ [Site.slotMix])) ++ (@List.nil Site) ++ (@List.nil Site)) := by
  simp only [slotEvents, plainLinear, draw, ReplayShape.exit, Epoch1.exit, slotInputEvents,
    products, crossings, Option.toList_map, List.flatMap_append, List.flatMap_map]
  exact ((((((Within.optional _ _ (fun _ => ((Within.draws _ _ _ _ _ _).append (Within.draws
        _ _ _ _ _ _)))).append ((Within.optional _ _ (fun _ => (Within.draws _ _ _ _ _
        _))).append (Within.optional _ _ (fun _ => (Within.draws _ _ _ _ _ _))))).append
        ((Within.optional _ _ (fun _ => (((Within.draws _ _ _ _ _ _).append (Within.check _
        (Within.absorb _ (Within.empty _)))).append (Within.draws _ _ _ _ _ _)))).append
        (Within.optional _ _ (fun _ => (((Within.draws _ _ _ _ _ _).append (Within.check _
        (Within.absorb _ (Within.empty _)))).append (Within.draws _ _ _ _ _ _)))))).append
        (Within.branch _ (Within.empty _) ((Within.draws _ _ _ _ _ _).append (Within.draws _
        _ _ _ _ _)))).append (Within.rounds _ _)).append (Within.check _ (Within.absorb _
        (Within.empty _))))

private theorem cycle_block (c : Bool) :
    Within c shape.cycleEvents
      ([Site.link] ++ ((@List.nil Site) ++ (@List.nil Site)) ++ [Site.batching .cycles] ++ (@List.nil Site) ++ (@List.nil Site) ++ [Site.straddleWeights] ++ (((@List.nil Site) ++
      [Site.productReads .gf]) ++ ((@List.nil Site) ++ [Site.productReads .cl])) ++ (@List.nil Site) ++ [Site.pointerCertificate]) := by
  simp only [cycleEvents, plainLinear, draw, ReplayShape.exit, Epoch1.exit, products,
    Option.toList_map, List.flatMap_append, List.flatMap_map]
  exact (((((((((Within.draws _ _ _ _ _ _).append (Within.branch _ (Within.empty _)
        (Within.absorb _ (Within.empty _)))).append (Within.draws _ _ _ _ _ _)).append
        (Within.rounds _ _)).append (Within.check _ (Within.absorb _ (Within.empty
        _)))).append (Within.draws _ _ _ _ _ _)).append ((Within.optional _ _ (fun _ =>
        ((Within.absorb _ (Within.check _ (Within.empty _))).append (Within.draws _ _ _ _ _
        _)))).append (Within.optional _ _ (fun _ => ((Within.absorb _ (Within.check _
        (Within.empty _))).append (Within.draws _ _ _ _ _ _)))))).append (Within.check _
        (Within.empty _))).append (Within.optional _ _ (fun _ => (Within.absorb _
        (Within.draws _ _ _ _ _ _)))))

private theorem read_block (c : Bool) :
    Within c shape.readEvents
      ([Site.output] ++ ([Site.readProtection] ++ [Site.ramProtect]) ++ [Site.batching .read] ++ (@List.nil Site) ++ (@List.nil Site)) := by
  simp only [readEvents, plainLinear, draw, ReplayShape.exit, Epoch1.exit]
  exact (((((Within.draws _ _ _ _ _ _).append (Within.branch _ (Within.draws _ _ _ _ _ _)
        (Within.draws _ _ _ _ _ _))).append (Within.draws _ _ _ _ _ _)).append (Within.rounds
        _ _)).append (Within.check _ (Within.absorb _ (Within.empty _))))

private theorem image_block (c : Bool) :
    Within c shape.imageEvents
      (((@List.nil Site) ++ [Site.batching .image] ++ (@List.nil Site) ++ (@List.nil Site) ++ [Site.staticColumns .image]) ++ (@List.nil Site)) := by
  simp only [imageEvents, plainLinear, draw, ReplayShape.exit, Epoch1.exit]
  exact (Within.branch _ (((((Within.absorb _ (Within.empty _)).append (Within.draws _ _ _ _
        _ _)).append (Within.rounds _ _)).append (Within.check _ (Within.absorb _
        (Within.empty _)))).append (Within.draws _ _ _ _ _ _)) (Within.empty _))

private theorem value_block (c : Bool) :
    Within c shape.valueEvents
      ([Site.challenges .value] ++ [Site.batching .value] ++ (@List.nil Site) ++ (@List.nil Site)) := by
  simp only [valueEvents, plainLinear, draw, ReplayShape.exit, Epoch1.exit]
  exact ((((Within.draws _ _ _ _ _ _).append (Within.draws _ _ _ _ _ _)).append
        (Within.rounds _ _)).append (Within.check _ (Within.absorb _ (Within.empty _))))

private theorem bytecode_block (c : Bool) :
    Within c shape.bytecodeEvents
      (((@List.nil Site) ++ (@List.nil Site)) ++ [Site.challenges .bytecode] ++ ([Site.binaryRecords .gf] ++ [Site.binaryRecords .cl])
      ++ [Site.ports] ++ [Site.batching .bytecode] ++ (@List.nil Site) ++ (@List.nil Site) ++ ([Site.staticColumns .bytecode] ++ (@List.nil Site))) := by
  simp only [bytecodeEvents, plainLinear, draw, ReplayShape.exit, Epoch1.exit, products,
    Option.toList_map, List.flatMap_append, List.flatMap_map]
  exact ((((((((Within.branch _ (Within.empty _) (Within.check _ (Within.empty _))).append
        (Within.draws _ _ _ _ _ _)).append ((Within.optional _ _ (fun _ => (Within.draws _ _
        _ _ _ _))).append (Within.optional _ _ (fun _ => (Within.draws _ _ _ _ _
        _))))).append (Within.draws _ _ _ _ _ _)).append (Within.draws _ _ _ _ _ _)).append
        (Within.rounds _ _)).append (Within.check _ (Within.absorb _ (Within.empty
        _)))).append (Within.branch _ (Within.draws _ _ _ _ _ _) (Within.empty _)))

private theorem reduction_block (c : Bool) :
    Within c shape.reductionEvents
      ([Site.challenges .reduction] ++ ((@List.nil Site) ++ ([Site.familyGammas .gf] ++ ([Site.familyGammas .integer] ++
      (@List.nil Site)) ++ [Site.familyGammas .cl] ++ ((@List.nil Site) ++ [Site.familyGammas .straddle]))) ++ [Site.batching
      .reduction] ++ (@List.nil Site) ++ (@List.nil Site)) := by
  simp only [reductionEvents, plainLinear, draw, ReplayShape.exit, Epoch1.exit, familyGroups,
    branch_flatMap, flatMap_one, List.flatMap_nil, List.flatMap_append,
    List.flatMap_map]
  exact (((((Within.draws _ _ _ _ _ _).append (Within.branch _ (Within.empty _)
        ((((Within.optional _ _ (fun _ => (Within.draws _ _ _ _ _ _))).append (Within.branch
        _ (Within.draws _ _ _ _ _ _) (Within.empty _))).append (Within.optional _ _ (fun _ =>
        (Within.draws _ _ _ _ _ _)))).append (Within.branch _ (Within.empty _) (Within.draws
        _ _ _ _ _ _))))).append (Within.draws _ _ _ _ _ _)).append (Within.rounds _
        _)).append (Within.check _ (Within.absorb _ (Within.empty _))))

private theorem opening_block (c : Bool) :
    Within c shape.openingEvents
      (([Site.challenges .columns] ++ [Site.batching .columns] ++ (@List.nil Site) ++ (@List.nil Site)) ++ ([Site.sheetFold] ++ [Site.rho])) := by
  simp only [openingEvents, plainLinear, draw, ReplayShape.exit, Epoch1.exit]
  exact (Within.branch _ ((((Within.draws _ _ _ _ _ _).append (Within.draws _ _ _ _ _
        _)).append (Within.rounds _ _)).append (Within.absorb _ (Within.check _ (Within.empty
        _)))) ((Within.draws _ _ _ _ _ _).append (Within.draws _ _ _ _ _ _)))

private def mainOrder : List Site :=
  [.sparsePrologue, .auxiliaryCoefficients, .f2, .batching .outer, .membership, .gather,
    .binaryGather .gf, .binaryGather .cl, .straddleValue .load, .straddleGather .load,
    .straddleValue .store, .straddleGather .store, .slotLanes, .slotMix, .link, .batching
    .cycles, .straddleWeights, .productReads .gf, .productReads .cl, .pointerCertificate,
    .output, .readProtection, .ramProtect, .batching .read, .batching .image, .staticColumns
    .image, .challenges .value, .batching .value, .challenges .bytecode, .binaryRecords .gf,
    .binaryRecords .cl, .ports, .batching .bytecode, .staticColumns .bytecode, .challenges
    .reduction, .familyGammas .gf, .familyGammas .integer, .familyGammas .cl, .familyGammas
    .straddle, .batching .reduction, .challenges .columns, .batching .columns, .sheetFold,
    .rho]

private theorem mainOrder_unique : mainOrder.Nodup := by
  simp [mainOrder]

private theorem mainOrder_no_whir (w : WhirSite) : Site.auxiliaryOpening w ∉ mainOrder := by
  simp [mainOrder]

private theorem mainOrder_no_front (n : ℕ) : List.Disjoint (frontOrder n) mainOrder := by
  intro site hfront hmain
  cases site <;> simp [frontOrder] at hfront <;> simp [mainOrder] at hmain

private theorem tags_nodup (c : Bool)
    (h : c = false → ∀ fr ∈ shape.front, (fr.opening.map WhirDraw.site).Nodup) :
    (shape.schedule.filterMap (siteTag c)).Nodup := by
  obtain ⟨n, hn⟩ := shape.front_within c
  obtain ⟨ws, hw, hs⟩ := shape.opening_within c h
  let mid := shape.outerEvents ++ shape.slotEvents ++ shape.cycleEvents ++ shape.readEvents ++
    shape.imageEvents ++ shape.valueEvents ++ shape.bytecodeEvents ++ shape.reductionEvents ++
    shape.openingEvents
  have he : shape.schedule = shape.frontEvents ++ mid ++
      (shape.front.map FrontShape.openingEvents).getD [] := by
    simp only [schedule, mid, List.append_assoc]
  rw [he]
  have hmid := ((((((((shape.outer_block c).append (shape.slot_block c)).append
    (shape.cycle_block c)).append (shape.read_block c)).append (shape.image_block c)).append
    (shape.value_block c)).append (shape.bytecode_block c)).append (shape.reduction_block c)).append
    (shape.opening_block c)
  exact tag_finish (xs := mainOrder) hn hs hw hmid mainOrder_unique mainOrder_no_whir
    mainOrder_no_front

/-- The draws are distinct when the opening sites are distinct. -/
theorem draw_sites_unique
    (h : ∀ fr ∈ shape.front, (fr.opening.map WhirDraw.site).Nodup) : shape.sites.Nodup := by
  have he : (fun e => (Event.squeeze? e).map Squeeze.site) = siteTag false := by
    funext e
    cases e <;> rfl
  rw [sites, squeezes, List.map_filterMap, he]
  exact shape.tags_nodup false (fun _ => h)

private theorem event_ids_nodup (e : Event) : (e.nodes.map Node.id).Nodup := by
  cases e with
  | absorb _ | check _ | phase _ _ => simp [Event.nodes]
  | squeeze s =>
    let parts := s.parts.filter (Epoch1.coordinates · ≠ 0)
    rw [Event.nodes, Squeeze.nodes]
    split
    · simp
    · have hd : ((List.range parts.length).map (NodeId.draw s.site ·)).Nodup :=
        List.nodup_range.map (by intro i j h; simpa using h)
      rw [List.range_eq_range', ← List.zipIdx_map_snd 0 parts, List.map_map] at hd
      rw [List.map_map]
      exact hd
  | rounds w =>
    have hd : ((List.range w.degrees.length).map (NodeId.round w.stage ·)).Nodup :=
      List.nodup_range.map (by intro i j h; simpa using h)
    rw [List.range_eq_range', ← List.zipIdx_map_snd 0 w.degrees, List.map_map] at hd
    rw [Event.nodes, Window.nodes, List.map_map]
    exact hd

private theorem draw_tag {e : Event} {s : Site} {i : ℕ}
    (h : NodeId.draw s i ∈ e.nodes.map Node.id) : siteTag true e = some s := by
  cases e with
  | absorb _ | check _ | phase _ _ | rounds _ =>
    simp [Event.nodes, Window.nodes, siteTag] at h ⊢ <;> grind
  | squeeze q =>
    rw [Event.nodes, Squeeze.nodes] at h
    split at h
    · simp at h
    · rename_i hn
      simp [siteTag, hn] at h ⊢
      grind

private theorem round_tag {e : Event} {s : Stage} {i : ℕ}
    (h : NodeId.round s i ∈ e.nodes.map Node.id) : ∃ w, e.window? = some w ∧ w.stage = s := by
  cases e with
  | absorb _ | check _ | phase _ _ | rounds _ =>
    simp [Event.nodes, Window.nodes, Event.window?] at h ⊢ <;> grind
  | squeeze q =>
    rw [Event.nodes, Squeeze.nodes] at h
    split at h <;> simp at h

/-- Distinct stages and distinct charged sites give distinct ledger identifiers. -/
theorem ledger_ids_unique (hw : (shape.windows.map Window.stage).Nodup) :
    (shape.nodes.map Node.id).Nodup := by
  have hs := shape.tags_nodup true (by simp)
  rw [List.Nodup, List.pairwise_filterMap] at hs
  rw [windows, List.Nodup, List.pairwise_map, List.pairwise_filterMap] at hw
  rw [nodes, List.map_flatMap, List.nodup_flatMap]
  refine ⟨fun e _ => event_ids_nodup e, (hs.and hw).imp ?_⟩
  intro a b h id ha hb
  cases id with
  | draw s i => exact h.1 _ (draw_tag ha) _ (draw_tag hb) rfl
  | round s i =>
    obtain ⟨u, hu, he⟩ := round_tag ha
    obtain ⟨v, hv, hf⟩ := round_tag hb
    exact h.2 u hu v hv (he.trans hf.symm)

end BinaryJoltQed.Piop.Ledger.Epoch1.ReplayShape
