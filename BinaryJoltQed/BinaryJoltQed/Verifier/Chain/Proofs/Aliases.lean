import BinaryJoltQed.Verifier.Chain.Defs.Points

/-!
# Alias points

The verifier uses the slice of each member. The canonical witness names a second member in the same batch and proves that it produces the canonical opening.
-/

namespace BinaryJoltQed.Verifier.Chain

open BinaryJoltQed.Protocol Stages Transcript

variable {a : Admitted}

open Router Memory

/-- The two batches with aliases evaluate their member maps on their respective round windows. -/
def aliasPoint (t : Trace a) (k : Member) (q : OpeningId) : Option (Array F128) :=
  match k.relation with
  | .routerCycleVariant | .routerCycleShift | .routerCycleMemory
  | .routerCycleCompare | .routerCycleBranch =>
    Cycles.pointMap (cyclesIn t.outer.2 t.slots.2).x q (slice k t.cycles.1.rounds)
  | .registersValEvaluation | .ramValEvaluation =>
    let i := Value.In.fromRead t.read.2
    some (Value.pointMap i.aRam.toArray i.p.toArray q (slice k t.value.1.rounds))
  | _ => none

private def SamePoint (t : Trace a) (b : Batch) (k : Member) (pair : OpeningId × OpeningId) :=
  ∃ producer ∈ b.members, producer.relation = pair.2.relation ∧
    pair.2 ∈ producer.output.openings ∧
    (aliasPoint t k pair.1).isSome ∧ aliasPoint t k pair.1 = aliasPoint t producer pair.2

private theorem cycleMap (t : Trace a) (j : Fin 5) (q : OpeningId) :
    aliasPoint t (Cycles.member a.logT j) q =
      Cycles.pointMap t.slots.2.x q t.cycles.1.rounds := by
  unfold aliasPoint
  simp only [Cycles.pointMap, slice_whole _ (Cycles.member_offset _ j) (Cycles.member_rounds _ j),
    Cycles.member_rounds a.logT j]
  fin_cases j <;> rfl

private theorem cycleAliases (t : Trace a) :
    ∀ k ∈ (Batches.routerCycles a.logT).members, ∀ p ∈ k.aliases,
      SamePoint t (Batches.routerCycles a.logT) k p := by
  rw [Cycles.members_routerCycles]
  intro k hk
  obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hk
  have variant : Cycles.member a.logT 0 ∈ List.ofFn (Cycles.member a.logT) :=
    List.mem_ofFn.mpr ⟨0, rfl⟩
  have shift : Cycles.member a.logT 1 ∈ List.ofFn (Cycles.member a.logT) :=
    List.mem_ofFn.mpr ⟨1, rfl⟩
  intro p hp
  fin_cases j <;>
    simp [Cycles.member, Cycles.spec, Batches.MemberSpec.place, Batches.routerCycleVariantMember,
      Batches.routerCycleShiftMember, Batches.routerCycleMemoryMember,
      Batches.routerCycleCompareMember, Batches.routerCycleBranchMember, Batches.aliasOf] at hp <;>
    rcases hp with rfl | rfl | rfl | rfl | rfl
  all_goals
    unfold SamePoint
    rw [Cycles.members_routerCycles]
    first
    | refine ⟨_, variant, rfl, ?_, ?_, ?_⟩
    | refine ⟨_, shift, rfl, ?_, ?_, ?_⟩
  all_goals
    first
    | rw [cycleMap, cycleMap]; rfl
    | rw [cycleMap]; rfl
    | simp [Cycles.member, Cycles.spec, Batches.MemberSpec.place, Batches.routerCycleVariantMember,
        Batches.routerCycleShiftMember, Expr.openings, Batches.expr, Batches.virt, Batches.comm,
        Batches.aliasOf, Source.opening?]

private theorem valueAliases (t : Trace a) :
    ∀ k ∈ (Batches.memoryValue a.logT).members, ∀ p ∈ k.aliases,
      SamePoint t (Batches.memoryValue a.logT) k p := by
  rw [Value.members_memoryValue]
  have hr : (Value.memberR a.logT).aliases = [] := rfl
  have hm : (Value.memberM a.logT).aliases =
      [Batches.aliasOf (.virtual .store) .ramValEvaluation .registersValEvaluation,
       Batches.aliasOf (.committed .inc) .ramValEvaluation .registersValEvaluation] := rfl
  simp only [List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true,
    hr, hm, true_and, and_true]
  constructor <;> refine ⟨Value.memberR a.logT, List.mem_cons_self, rfl, ?_, rfl, ?_⟩
  all_goals
    first
    | unfold aliasPoint
      have hM : slice (Value.memberM a.logT) t.value.1.rounds = t.value.1.rounds :=
        Vector.toArray_inj.mp (slice_whole _ (Value.memberM_offset _) (Value.memberM_rounds _))
      have hR : slice (Value.memberR a.logT) t.value.1.rounds = t.value.1.rounds :=
        Vector.toArray_inj.mp (slice_whole _ (Value.memberR_offset _) (Value.memberR_rounds _))
      rw [hM, hR]
      rfl
    | simp [Value.memberR, Batches.MemberSpec.place, Batches.registersValEvaluationMember,
        Expr.openings, Batches.expr, Batches.virt, Batches.comm, Batches.aliasOf, Source.opening?]

/-- Every alias and its canonical producer open at the same present point. -/
theorem alias_point_eq (t : Trace a) :
    ∀ b ∈ batches a.logT a.widths, ∀ k ∈ b.members, ∀ pair ∈ k.aliases,
      ∃ producer ∈ b.members, producer.relation = pair.2.relation ∧
        pair.2 ∈ producer.output.openings ∧ (aliasPoint t k pair.1).isSome ∧
          aliasPoint t k pair.1 = aliasPoint t producer pair.2 := by
  change ∀ b ∈ batches a.logT a.widths, ∀ k ∈ b.members, ∀ pair ∈ k.aliases, SamePoint t b k pair
  simp only [batches, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true]
  refine ⟨?_, ?_, cycleAliases t, ?_, valueAliases t, ?_, ?_⟩
  all_goals
    simp [Batches.spartanOuter, Batches.routerSlots, Batches.memoryRead, Batches.memoryBytecode,
      Batches.reduceCycles, Batches.place, Batches.MemberSpec.place, Batches.spartanOuterMember,
      Batches.routerShortMember, Batches.registersReadCheckingMember, Batches.ramReadCheckingMember,
      Batches.ramOutputCheckMember, Batches.bytecodeReadAddressMember, Batches.bytecodeReadCycleMember,
      Batches.ramRaProductMember, Batches.bitsReductionMember, Batches.chunkMirrorMember]

end BinaryJoltQed.Verifier.Chain
