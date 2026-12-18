import BinaryJoltQed.Verifier.Chain.Proofs.Context
import BinaryJoltQed.Verifier.Chain.Proofs.Flow

/-!
# Point and scalar agreement

The chain passes each consumer the producer's scalar at its opening point. The proof covers all catalogue edges at every admitted layout.
-/

namespace BinaryJoltQed.Verifier.Chain

open BinaryJoltQed.Protocol Stages Transcript

variable {a : Admitted}

open Exec Flow Memory
variable {m : Decode.Body a} {t : Trace a} {cs : Cuts}

/-- The output records use the coordinates of the shared context. -/
private structure Coordinates (t : Trace a) : Prop where
  outer : t.outer.2.outerPoint.toArray = twoPart (ctxOf t).ρ₁ (ctxOf t).r₁
  slots : t.slots.2.x.toArray = Array.ofFn (ctxOf t).x
  x : t.cycles.2.x.toArray = Array.ofFn (ctxOf t).x
  r₃ : t.cycles.2.r₃.toArray = Array.ofFn (ctxOf t).r₃
  p : t.read.2.p.toArray = Array.ofFn (ctxOf t).p
  readBits : (Vector.ofFn fun j : Fin 6 => t.cycles.2.x[j.val]).toArray = Array.ofFn (ctxOf t).p
  ram : t.read.2.aRam.toArray = Array.ofFn (ctxOf t).aRam
  r₄ : t.read.2.r₄.toArray = Array.ofFn (ctxOf t).r₄
  valueRam : t.value.2.aRam = t.read.2.aRam
  valueBits : t.value.2.p = t.read.2.p
  r₅ : t.value.2.r₅.toArray = Array.ofFn (ctxOf t).r₅
  bc : t.bytecode.2.aBc.toArray = Array.ofFn (ctxOf t).aBc

private theorem coordinates (h : Prefix m t 7 cs) : Coordinates t := by
  have g := ctxOf_agrees h
  have c := (g.cycles (by decide)).1
  have r := (g.read (by decide)).1
  have v := (g.value (by decide)).1
  have d := (g.reduce (by decide)).1
  have ho : List.ofFn (ctxOf t).ρ₁ ++ List.ofFn (ctxOf t).r₁ = t.outer.2.outerPoint.toList :=
    (g.slots (by decide)).1
  have hv := (Value.run_replay (h.value (by decide))).2
  refine ⟨?_, Value.toArray_eq_ofFn c.1, Value.toArray_eq_ofFn d.x, Value.toArray_eq_ofFn d.r₃,
    Value.toArray_eq_ofFn v.p, Value.toArray_eq_ofFn r.1, Value.toArray_eq_ofFn d.aRam,
    Value.toArray_eq_ofFn d.r₄, ?_, ?_, Value.toArray_eq_ofFn d.r₅, Value.toArray_eq_ofFn d.aBc⟩
  · apply Array.toList_inj.mp
    rw [twoPart, Array.toList_append, Array.toList_ofFn, Array.toList_ofFn, ho]
    rfl
  · rw [hv]; rfl
  · rw [hv]; rfl

private def Transfer (t : Trace a) (j : Nat) (q : OpeningId) : Prop :=
  match origin q.relation with
  | none => True
  | some i => outputValue t i q = inputValue t j q ∧
    received t j q = sent t i q ∧ sent t i q = pointOf (ctxOf t) q

open Batches in
private theorem frontTransfers (g : Coordinates t) :
    ∀ k ∈ (Batches.routerSlots).members, ∀ q ∈ Flow.Member.consumes k, Transfer t 1 q := by
  simp only [routerSlots, routerShortMember, place, MemberSpec.place,
    List.map_cons, List.map_nil, Flow.Member.consumes, Expr.openings, List.mem_eraseDups,
    expr, Batches.virt, List.forall_mem_flatMap, List.forall_mem_filterMap,
    List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true,
    Source.opening?, Option.some.injEq, reduceCtorEq, forall_eq', and_true, true_and,
    Transfer, origin]
  repeat' apply And.intro
  all_goals try rfl
  all_goals
    simp only [sent, pointOf, g.outer, SpartanOuter.Out.point,
      SpartanOuter.azId, SpartanOuter.bzId, SpartanOuter.czId, or_true, true_or, ↓reduceIte,
      twoPart]

open Batches in
private theorem routerTransfers (g : Coordinates t) :
    ∀ k ∈ (Batches.routerCycles a.logT).members, ∀ q ∈ Flow.Member.consumes k, Transfer t 2 q := by
  simp only [routerCycles, routerCycleVariantMember, routerCycleShiftMember, routerCycleMemoryMember,
    routerCycleCompareMember, routerCycleBranchMember, routerFoldInput, place, MemberSpec.place,
    List.map_cons, List.map_nil, Flow.Member.consumes, Expr.openings, List.mem_eraseDups,
    expr, Batches.virt, List.forall_mem_flatMap, List.forall_mem_filterMap,
    List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true,
    Source.opening?, Option.some.injEq, forall_eq', and_true,
    Transfer, origin]
  repeat' apply And.intro
  all_goals
    first
    | simp only [sent, received, cyclesIn, Router.Slots.Out.point, Router.Slots.pointMap, Router.Slots.foldPoint,
      pointOf, g.slots, slotPoint_sourceSlots, slotPoint_selectSlots, twoPart]
    | rfl

open Batches in
private theorem readsTransfers (g : Coordinates t) :
    ∀ k ∈ (Batches.memoryRead a.logT a.widths).members, ∀ q ∈ Flow.Member.consumes k, Transfer t 3 q := by
  simp only [memoryRead, registersReadCheckingMember, ramReadCheckingMember, ramOutputCheckMember, place, MemberSpec.place,
    List.map_cons, List.map_nil, Flow.Member.consumes, Expr.openings, List.mem_eraseDups,
    expr, Batches.virt, List.forall_mem_flatMap, List.forall_mem_filterMap,
    List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true,
    Source.opening?, Option.some.injEq, reduceCtorEq, forall_eq', and_true, true_and,
    Transfer, origin]
  repeat' apply And.intro
  all_goals try rfl
  all_goals
    simp only [sent, received, pointOf, routerCyclePoint, Router.Cycles.Out.point,
      Router.Cycles.pointMap, Router.Cycles.cyclePoint, g.x, g.r₃, g.readBits,
      Read.In.fromRouter, twoPart, slicePt_ofFn, EvalContext.p]
    rfl

open Batches in
private theorem valuesTransfers (g : Coordinates t) :
    ∀ k ∈ (Batches.memoryValue a.logT).members, ∀ q ∈ Flow.Member.consumes k, Transfer t 4 q := by
  simp only [memoryValue, registersValEvaluationMember, ramValEvaluationMember, place, MemberSpec.place,
    List.map_cons, List.map_nil, Flow.Member.consumes, Expr.openings, List.mem_eraseDups,
    expr, Batches.virt, List.forall_mem_flatMap, List.forall_mem_filterMap,
    List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true,
    Source.opening?, Option.some.injEq, reduceCtorEq, forall_eq', and_true, true_and,
    Transfer, origin]
  repeat' apply And.intro
  all_goals try rfl
  all_goals
    simp only [sent, Read.Out.point, g.ram, g.r₄, g.p,
      slicePt_ofFn, pointOf, twoPart, EvalContext.aReg]
  rfl

open Batches in
private theorem bytecodeTransfers (g : Coordinates t) :
    ∀ k ∈ (Batches.memoryBytecode a.widths).members, ∀ q ∈ Flow.Member.consumes k, Transfer t 5 q := by
  obtain ⟨hv, hs, ha, hk⟩ := (ctxOf t).factorPoint_eq_slice
  have reg := Value.aReg_extract (ctxOf t) t.read.2.aRam a.dims.ram.1
    (by rw [← Array.toList_ofFn, ← g.ram]; rfl)
  simp only [memoryBytecode, bytecodeReadAddressMember, place, MemberSpec.place,
    List.map_cons, List.map_nil, Flow.Member.consumes, Expr.openings, List.mem_eraseDups,
    expr, Batches.virt, List.forall_mem_flatMap, List.forall_mem_filterMap,
    List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true,
    Source.opening?, Option.some.injEq, reduceCtorEq, forall_eq', and_true, true_and,
    List.cons_append, List.nil_append, Transfer, origin]
  repeat' apply And.intro
  all_goals try rfl
  all_goals
    simp only [received, sent, bytecodePoint, Memory.Bytecode.In.fromUpstream, Router.Cycles.Out.point,
      Router.Cycles.pointMap, Router.Cycles.cyclePoint, Read.Out.point, Value.Out.point,
      Value.pointMap, pointOf, routerCyclePoint, twoPart, g.x, g.r₃, g.valueRam, g.r₄, g.r₅,
      reg, hv, hs, ha, hk]
    try simp only [g.ram, slicePt_ofFn, EvalContext.p, EvalContext.aReg]
  all_goals rfl

open Batches in
private theorem reduceTransfers (g : Coordinates t) :
    ∀ k ∈ (Batches.reduceCycles a.logT a.widths).members, ∀ q ∈ Flow.Member.consumes k, Transfer t 6 q := by
  simp only [reduceCycles, bytecodeReadCycleMember, ramRaProductMember, bitsReductionMember, chunkMirrorMember, place, MemberSpec.place,
    List.map_cons, List.map_nil, Flow.Member.consumes, Expr.openings, List.mem_eraseDups,
    expr, Batches.virt, Batches.comm, List.forall_mem_flatMap, List.forall_mem_filterMap,
    List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true,
    Source.opening?, Option.some.injEq, reduceCtorEq, forall_eq', and_true, true_and,
    Transfer, origin]
  repeat' apply And.intro
  all_goals try rfl
  all_goals
    simp only [received, sent, reducePoint, reduceIn, Router.Cycles.Out.point, Router.Cycles.pointMap,
      Router.Cycles.cyclePoint, Read.Out.point, Value.Out.point, Value.pointMap, g.valueRam,
      g.valueBits, Memory.Bytecode.Out.point_addressClaim, pointOf, routerCyclePoint, twoPart,
      g.x, g.r₃, g.p, g.ram, g.r₄, g.r₅, g.bc, slicePt_ofFn, EvalContext.p,
      EvalContext.posPoint]
  all_goals rfl

private theorem transfers (g : Coordinates t) :
    ∀ im ∈ indexedMembers (batches a.logT a.widths),
      ∀ q ∈ Flow.Member.consumes im.2, Transfer t im.1 q := by
  simp only [indexedMembers, batches, List.zipIdx_cons, List.zipIdx_nil, List.flatMap_cons,
    List.flatMap_nil, List.forall_mem_append, List.forall_mem_map, List.not_mem_nil,
    false_implies, implies_true, and_true]
  exact ⟨by simp [Batches.spartanOuter, Batches.place, Batches.spartanOuterMember,
    Batches.MemberSpec.place, Flow.Member.consumes, Expr.openings, Batches.expr],
    frontTransfers g, routerTransfers g, readsTransfers g, valuesTransfers g,
    bytecodeTransfers g, reduceTransfers g⟩

/-- Every flow edge carries the emitted value and the same present point at both ends. -/
theorem producer_point_eq (h : Prefix m t 7 cs) (e : Edge)
    (he : e ∈ edges (batches a.logT a.widths)) :
    ∃ u, sent t e.producer.1 e.opening = some u ∧ received t e.consumer.1 e.opening = some u ∧
      openingPoint (ctxOf t) e.opening = some u ∧
      outputValue t e.producer.1 e.opening = inputValue t e.consumer.1 e.opening := by
  obtain ⟨hp, im, hi, hc, hq⟩ := edge_data he
  have ho := (lookup_origin hp).1
  have hbase : e.opening ∈ baseOpenings (ctxOf t).logT (ctxOf t).widths := input_mem hi hq
  have ht := transfers (coordinates h) im hi e.opening hq
  unfold Transfer at ht
  rw [ho] at ht
  obtain ⟨value, handoff, point⟩ := ht
  obtain ⟨_, u, _, hu, _⟩ := pointOf_arity (ctxOf t) (fun _ _ => 0) _ hbase
  rw [hc]
  exact ⟨u, point.trans hu, handoff.trans (point.trans hu),
    by simp [openingPoint, hbase, hu], value⟩

end BinaryJoltQed.Verifier.Chain
