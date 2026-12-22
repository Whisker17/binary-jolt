import BinaryJoltQed.Piop.Ledger.Proofs.Epoch1.FrontRows

/-!
# The live rows of the replay schedule

The sparse prologue, slot gathers and cycle draws account for all coverage rows between the
front and its auxiliary opening.
-/

namespace BinaryJoltQed.Piop.Ledger.Epoch1

private theorem quiet_draw_none {s : Site} (g : Guard) (parts : List (List ChallengeGroup))
    (sh : List (Subdraw × ℕ)) (h : s.coverage? = none) :
    (draw s g parts sh).filterMap Event.coverage? = [] := by
  unfold draw fieldDraw
  split <;> simp [List.filterMap_cons, Event.coverage?, h]

private theorem quiet_rounds_none (w : Window) (h : (Event.rounds w).coverage? = none) :
    (sumcheck w).filterMap Event.coverage? = [] := by
  unfold sumcheck
  split <;> simp [List.filterMap_cons, h]

private def captured (es : List Event) := es.filterMap Event.coverage?

private theorem quiet_draw (s : Site) (g : Guard) (parts : List (List ChallengeGroup))
    (sh : List (Subdraw × ℕ)) :
    (draw s g parts sh).filterMap Event.coverage? =
      if s.coverage?.isSome then captured (draw s g parts sh) else [] := by
  cases h : s.coverage? with
  | none => exact quiet_draw_none g parts sh h
  | some _ => rfl

private theorem quiet_rounds (w : Window) :
    (sumcheck w).filterMap Event.coverage? =
      if (Event.rounds w).coverage?.isSome then captured (sumcheck w) else [] := by
  cases h : (Event.rounds w).coverage? with
  | none => exact quiet_rounds_none w h
  | some _ => rfl

private theorem quiet_branch (p : Prop) [Decidable p] (a b : List Event) :
    (if p then a else b).filterMap Event.coverage? =
      if p then a.filterMap Event.coverage? else b.filterMap Event.coverage? := by split <;> rfl

namespace ReplayShape

variable (shape : ReplayShape)

private theorem sparse_covered :
    Covers ((shape.front.map FrontShape.sparseEvents).getD [])
      ((shape.front.filter (fun fr => coordinates fr.prologueGroups != 0)).toList.map
        (fun fr => drawRow .sparsePrologue (coordinates fr.sparseGroups +
          if fr.auxiliary then fr.plan.levels.length - 1 else 0))) := by
  cases h : shape.front with
  | none => exact fun _ => rfl
  | some fr =>
    have hc : coordinates fr.prologueGroups = coordinates fr.sparseGroups +
        if fr.auxiliary then fr.plan.levels.length - 1 else 0 := by
      cases ha : fr.auxiliary <;> simp [FrontShape.prologueGroups, FrontShape.auxiliaryGroups,
        ha, coords_append, group_coordinates, GroupKind.len]
    cases ha : fr.auxiliary <;> by_cases hz : coordinates fr.prologueGroups = 0 <;>
      simp [Covers, List.filter_cons, FrontShape.sparseEvents, quiet_draw, ha, hz, Event.coverage?,
        Site.coverage?, List.filterMap_cons, CoverageRow.live, drawRow, merge_plain, query,
        Option.filter] <;> simp [hc, ha, merge_plain, query, List.filter_cons, CoverageRow.live]

private theorem slots_covered :
    Covers shape.slotInputEvents
      (shape.reserved.toList.flatMap (fun bridge =>
        [⟨.membership, (bridge.logRecords != 0).toNat, .fixed bridge.logRecords, []⟩,
          drawRow .gather (bridge.endpointCount + 2)]) ++
      shape.products.map (fun (product, dims) => drawRow .binaryGather
        (dims.recordBits + 5 + 4 * (decide (shape.finalProduct = some product)).toNat)) ++
      shape.crossings.flatMap (fun (family, records) =>
        [drawRow (.straddleValue family) (straddleValueWidth family records),
          drawRow (.straddleGather family)
            (3 + 4 * (decide (shape.finalCrossing = some family)).toNat)])) := by
  unfold slotInputEvents
  refine Covers.right (Covers.append (Covers.append ?_ ?_) ?_) ?_
  · apply Covers.flatMap
    intro b
    by_cases h : b.logRecords = 0 <;>
      simp [Covers, List.filter_cons, nonzero_executions, plainLinear, draw, fieldDraw, group_coordinates, GroupKind.len, h,
        List.filterMap_cons, Event.coverage?, Site.coverage?, Squeeze.coordinates,
        Squeeze.groups, CoverageRow.live, drawRow, merge_plain, query]
  · apply Covers.map
    rintro ⟨p, d⟩
    by_cases h : shape.finalProduct = some p <;>
      simp [Covers, List.filter_cons, draw, fieldDraw, gatherParts, h, coords_append, group_coordinates,
        GroupKind.len, List.filterMap_cons, Event.coverage?, Site.coverage?, Squeeze.coordinates,
        Squeeze.groups, CoverageRow.live, drawRow, merge_plain, query, Nat.add_assoc]
  · apply Covers.flatMap
    rintro ⟨f, n⟩
    by_cases h : shape.finalCrossing = some f <;> cases f <;>
      simp [Covers, List.filter_cons, draw, fieldDraw, gatherParts, h, straddleValueWidth, coords_append,
        group_coordinates, GroupKind.len, List.filterMap_cons, Event.coverage?, Site.coverage?,
        Squeeze.coordinates, Squeeze.groups, CoverageRow.live, drawRow, merge_plain, query]
  · simp [Silent, -List.filterMap_eq_nil_iff, quiet_branch, plainLinear, quiet_draw, Site.coverage?]

private theorem cycle_covered :
    Covers shape.cycleEvents
      ((if shape.crossings.isEmpty then [] else [drawRow .straddleWeights shape.crossings.length]) ++
        shape.reserved.toList.map (fun bridge => drawRow .pointerCertificate
          (coordinates bridge.pointerGroups + bridge.readCount)
          ((.recordCoefficients, bridge.sourceCount + 1) ::
            if bridge.readCount = 0 then [] else [(.columnReads, bridge.readCount)]))) := by
  unfold cycleEvents
  refine Covers.append (Covers.right (Covers.right (Covers.left ?_ ?_) ?_) ?_) ?_
  · simp [Silent, -List.filterMap_eq_nil_iff, quiet_branch, plainLinear, quiet_draw, quiet_rounds, ReplayShape.exit,
      Epoch1.exit, List.filterMap_cons, Event.coverage?, Site.coverage?]
  · cases h : shape.crossings <;>
      simp [Covers, List.filter_cons, plainLinear, draw, fieldDraw, group_coordinates, GroupKind.len,
        List.filterMap_cons, Event.coverage?, Site.coverage?, Squeeze.coordinates,
        Squeeze.groups, CoverageRow.live, drawRow, merge_plain, query]
  · simp [Silent, -List.filterMap_eq_nil_iff, List.filterMap_flatMap, List.flatMap_eq_nil_iff, plainLinear, quiet_draw,
      Site.coverage?, List.filterMap_cons, Event.coverage?]
  · rfl
  · apply Covers.map
    intro b
    have hp : 0 < coordinates b.pointerGroups := by
      simp only [BridgePlan.pointerGroups, coords_append, group_coordinates, GroupKind.len]
      omega
    simp [Covers, List.filter_cons, draw, fieldDraw, BridgePlan.sharedGroups, coords_append, group_coordinates,
      GroupKind.len, hp.ne', List.filterMap_cons, Event.coverage?, Site.coverage?, Squeeze.coordinates,
      Squeeze.groups, CoverageRow.live, drawRow, merge_plain, query]

private theorem covered_prefix :
    Covers shape.frontEvents ((shape.front.map FrontShape.coverageRows).getD []) := by
  cases hm : shape.m with
  | absent | empty =>
    simp [front, frontEvents, hm, Covers, List.filterMap_cons, Event.coverage?]
  | reserved bridge fr =>
    simpa only [frontEvents, front, hm, Option.map_some, Option.getD_some] using front_covered fr

private theorem covered_opening :
    rowsOf ((shape.front.map FrontShape.openingEvents).getD []) =
      ((shape.front.map FrontShape.openingRows).getD []).filter CoverageRow.live := by
  cases shape.front with
  | none => rfl
  | some fr => exact fr.opening_rows

private theorem covers_finish {es fs : List Event} {rs ss : List CoverageRow}
    (he : Covers es rs) (hf : rowsOf fs = ss.filter CoverageRow.live) :
    rowsOf (es ++ fs) = (rs ++ ss).filter CoverageRow.live := by
  unfold rowsOf at hf ⊢
  rw [List.filterMap_append, he, hf, List.filter_append]

/-- The schedule produces every live coverage row in order. -/
theorem live_rows : shape.scheduleRows = shape.coverageRows.filter CoverageRow.live := by
  have outer : Covers shape.outerEvents
      ((shape.front.filter (fun fr => coordinates fr.prologueGroups != 0)).toList.map
        (fun fr => drawRow .sparsePrologue (coordinates fr.sparseGroups +
          if fr.auxiliary then fr.plan.levels.length - 1 else 0))) := by
    unfold outerEvents
    refine Covers.right (Covers.right (Covers.right (Covers.right shape.sparse_covered ?_)
      ?_) ?_) ?_
    all_goals
      simp [Silent, -List.filterMap_eq_nil_iff, plainLinear, quiet_draw, quiet_rounds, ReplayShape.exit, Epoch1.exit,
        List.filterMap_cons, Event.coverage?, Site.coverage?]
  have hslots : Silent (sumcheck ⟨.slots, .binary, 17, 2, [],
      if shape.pending then List.replicate 6 2 else [],
      if shape.pending then [(6, .slotExit :: if shape.crossings.isEmpty then [] else [.slotMemory])]
      else []⟩) := quiet_rounds_none _ rfl
  have htail : Silent (shape.readEvents ++ shape.imageEvents ++ shape.valueEvents ++
      shape.bytecodeEvents ++ shape.reductionEvents ++ shape.openingEvents) := by
    simp [Silent, -List.filterMap_eq_nil_iff, readEvents, imageEvents, valueEvents, bytecodeEvents, reductionEvents,
      openingEvents, plainLinear, quiet_draw, quiet_rounds, quiet_branch, ReplayShape.exit,
      Epoch1.exit, List.filterMap_cons, List.filterMap_flatMap, List.flatMap_eq_nil_iff,
      Event.coverage?, Site.coverage?]
  have hslots' := (shape.slots_covered.right hslots).right
    (show Silent (shape.exit .slots) from rfl)
  have h := covers_finish ((((shape.covered_prefix.append outer).append hslots').append
    shape.cycle_covered).right htail) shape.covered_opening
  simpa only [scheduleRows, schedule, slotEvents, coverageRows, List.append_assoc] using h

end ReplayShape

end BinaryJoltQed.Piop.Ledger.Epoch1
