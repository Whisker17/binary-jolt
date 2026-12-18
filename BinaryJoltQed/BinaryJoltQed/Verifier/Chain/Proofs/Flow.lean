import BinaryJoltQed.Verifier.Chain.Defs.Points

/-!
# Producers and consumers in the catalogue

The producer table records the batch and relation of each output. Every consumer key belongs to the opening inventory.
-/

namespace BinaryJoltQed.Verifier.Chain

open BinaryJoltQed.Protocol Stages Transcript

variable {a : Admitted}

open Exec Flow

open Batches in
theorem table_origin (l : Nat) (w : Layout.ChunkWidths) :
    ∀ entry ∈ producerTable (batches l w),
      origin entry.1.relation = some entry.2.1 ∧ entry.1.relation = entry.2.2 := by
  simp only [producerTable, indexedMembers, batches, spartanOuter, routerSlots, routerCycles, memoryRead, memoryValue,
    memoryBytecode, reduceCycles, place, List.map_cons, List.map_nil, List.flatMap_cons,
    List.flatMap_nil, List.append_nil, MemberSpec.place, spartanOuterMember, routerShortMember,
    routerCycleVariantMember, routerCycleShiftMember, routerCycleMemoryMember,
    routerCycleCompareMember, routerCycleBranchMember, registersReadCheckingMember,
    ramReadCheckingMember, ramOutputCheckMember, registersValEvaluationMember,
    ramValEvaluationMember, bytecodeReadAddressMember, bytecodeReadCycleMember,
    ramRaProductMember, bitsReductionMember, chunkMirrorMember, expr,
    routerFoldInput, aliasOf, Batches.virt, Batches.comm, Batches.stat,
    List.forall_mem_append, List.forall_mem_flatMap, List.forall_mem_filterMap,
    List.forall_mem_map, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true,
    Source.opening?, Option.some.injEq, reduceCtorEq, forall_eq', and_true, true_and,
    List.zipIdx_cons, List.zipIdx_nil, List.mem_range, List.cons_append, List.nil_append]
  repeat' first | exact ⟨rfl, rfl⟩ | constructor | intro

theorem lookup_origin {l : Nat} {w : Layout.ChunkWidths} {q : OpeningId}
    {p : Nat × RelationId} (h : producer (batches l w) q = some p) :
    origin q.relation = some p.1 ∧ q.relation = p.2 := by
  unfold producer lookupProducer at h
  obtain ⟨⟨o, i⟩, he, rfl⟩ := Option.map_eq_some_iff.mp h
  have heq := List.find?_some he
  have eq : o = q := eq_of_beq heq
  subst o
  exact table_origin _ _ _ (List.mem_of_find?_eq_some he)

theorem edge_data {bs : List Batch} {e : Edge} (he : e ∈ edges bs) :
    producer bs e.opening = some e.producer ∧
    ∃ im ∈ indexedMembers bs, e.consumer = (im.1, im.2.relation) ∧
      e.opening ∈ Flow.Member.consumes im.2 := by
  obtain ⟨im, hi, h⟩ := List.mem_flatMap.mp he
  obtain ⟨q, hq, h⟩ := List.mem_filterMap.mp h
  obtain ⟨p, hp, rfl⟩ := Option.map_eq_some_iff.mp h
  exact ⟨hp, im, hi, rfl, hq⟩

theorem input_mem {l : Nat} {w : Layout.ChunkWidths} {im : Nat × Member} {q : OpeningId}
    (hi : im ∈ indexedMembers (batches l w)) (hq : q ∈ Flow.Member.consumes im.2) :
    q ∈ baseOpenings l w := by
  obtain ⟨⟨b, i⟩, hb, h⟩ := List.mem_flatMap.mp hi
  obtain ⟨m, hm, rfl⟩ := List.mem_map.mp h
  have hb' : b ∈ batches l w := List.fst_mem_of_mem_zipIdx hb
  rw [baseOpenings, List.mem_eraseDups]
  exact List.mem_append_left _ (List.mem_flatMap.mpr ⟨b, hb', List.mem_flatMap.mpr
    ⟨m, hm, List.mem_append_left _ (List.mem_append_right _ hq)⟩⟩)

end BinaryJoltQed.Verifier.Chain
