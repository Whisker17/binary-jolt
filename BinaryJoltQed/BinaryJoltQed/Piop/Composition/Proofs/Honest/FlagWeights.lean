import BinaryJoltQed.Piop.Integer.Proofs.Endpoints
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.CommittedFront

/-!
# Scalar sources in the registered endpoints

A flag is constant across the word coordinates of the router. Its arithmetic
endpoint assigns weight only to the first of these coordinates.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Integer Integer.Records Integer.Bridge Hosted Verifier.Transcript
open private Endpoints.readBound from BinaryJoltQed.Piop.Integer.Proofs.Endpoint.Front

/-- The primitive decoder visits a flag only at column zero. -/
private theorem front_flag (plan : ConfiguredLayout)
    (weight : Fin (2 ^ plan.system.logBits) → F128) (op : MOpcode) (field : RecordFlag)
    (index : ℕ) (bit : Fin (2 ^ wordBits)) (outside : bit.val ≠ 0) :
    sourceSum plan weight (op, .flag field)
      (fun _ i b => if i = index ∧ b = bit.val then 1 else 0) = 0 := by
  refine Finset.sum_eq_zero fun slot _ => ?_
  cases plan.layout.slotRecord slot with
  | none => rfl
  | some pair =>
    obtain ⟨opcode, i⟩ := pair
    dsimp only
    split
    · apply List.sum_eq_zero
      rw [List.forall_mem_map]
      intro col present
      apply mul_eq_zero_of_right
      apply List.sum_eq_zero
      rw [List.forall_mem_map]
      intro term read
      have mem : col.1 ∈ columnReads opcode := by
        rw [(List.mem_zipIdx present).2.2]
        exact List.getElem_mem _
      by_cases flag : term.1 = .flag field
      · have zero := (Endpoints.readBound opcode _ mem term read).2 field flag
        simp [zero, Ne.symm outside]
      · simp [flag]
    · rfl

/-- A scalar endpoint has no weight in a nonzero word column. -/
private def ScalarFlags (claim : MEndpoint) : Prop :=
  ∀ field, claim.source = .flag field → ∀ index bit, claim.weight index bit ≠ 0 → bit.val = 0

/-- A comparison key is always a word. -/
private theorem key_flags (block : Block) (record : Fin block.logCapacity → F128)
    (point : Fin wordBits → F128) (key : ComparisonKey) (value : F128) :
    ScalarFlags (keyEndpoint block record point key value) := by
  cases key <;> simp [ScalarFlags, keyEndpoint, liveEndpoint]

/-- Only the scalar comparison outputs can contribute a flag to a sparse member. -/
private theorem member_flags {rounds : ℕ} (point : Fin rounds → F128) (block : Block)
    (values : List F128) :
    let pair := memberEndpoints point block values
    ∀ claim ∈ pair.1 ++ pair.2, ScalarFlags claim := by
  unfold memberEndpoints
  dsimp only
  split <;>
    simp only [List.forall_mem_append, List.forall_mem_cons, List.not_mem_nil, false_implies,
      implies_true, and_true, List.ofFn_succ, List.ofFn_zero, key_flags, true_and]
  case' isFalse =>
    by_cases signed : (comparisonOf block.opcode).target = .signedDivisor <;>
      simp only [signed, ↓reduceIte, List.forall_mem_cons, List.not_mem_nil, false_implies,
        implies_true, and_true]
  all_goals
    repeat' apply And.intro
    all_goals
      intro field source index bit nonzero
      by_contra outside
      simp [liveEndpoint] at source nonzero
    all_goals exact outside (congrArg Fin.val nonzero.2.1)

/-- Normalization and concatenation preserve the support of every scalar source. -/
private theorem endpoint_flags (stage : IntegerStage) (split : stage.Split)
    (shape : SparseShape) (draws : Fin shape.drawCount → F128) (batch : SparseBatch stage.extended)
    {nativeShape : NativeShape} (output : HostOutput nativeShape batch.shapes) (claim : MEndpoint)
    (mem : claim ∈ (stage.endpoints (nativeShape := nativeShape) split shape draws batch
      output).native) : ScalarFlags claim := by
  simp only [IntegerStage.endpoints, MEndpoints.append, frontEndpoints, sparseEndpoints,
    MEndpoints.ofList, List.mem_append, List.mem_filter] at mem
  rcases mem with ⟨front, _⟩ | ⟨sparse, _⟩
  · obtain ⟨piece, _, found⟩ := List.mem_filterMap.mp front
    generalize stage.catalogue.entry piece = entry at found
    obtain ⟨op, src⟩ := entry
    cases src <;> simp only [Option.some.injEq, reduceCtorEq] at found
    all_goals
      subst claim
      intro field source index bit nonzero
      cases source
    exact of_not_not fun outside =>
      nonzero (front_flag stage.plan (stage.originalWeight split) op _ index bit outside)
  · rcases sparse with (sign | words) | digits
    · obtain ⟨⟨block, i⟩, _, found⟩ := List.mem_filterMap.mp sign
      cases hs : block.opcode.integerClass.signExtension <;> simp [hs] at found
      subst claim
      intro field source
      contradiction
    · obtain ⟨pair, present, used⟩ := List.mem_flatMap.mp words
      obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp present
      rw [List.getElem_zipWith] at used
      exact member_flags _ _ _ _ (List.mem_append_left _ used)
    · obtain ⟨pair, present, used⟩ := List.mem_flatMap.mp digits
      obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp present
      rw [List.getElem_zipWith] at used
      exact member_flags _ _ _ _ (List.mem_append_right _ used)

/-- Each routed primitive agrees with the arithmetic record wherever it has nonzero weight. -/
theorem endpoint_source (stage : IntegerStage) (split : stage.Split)
    (shape : SparseShape) (draws : Fin shape.drawCount → F128) (batch : SparseBatch stage.extended)
    {nativeShape : NativeShape} (output : HostOutput nativeShape batch.shapes) (claim : MEndpoint)
    (mem : claim ∈ (stage.endpoints (nativeShape := nativeShape) split shape draws batch
      output).native) (source : CycleSource) (route : claim.source.router = some source)
    (record : MRecord) (index : ℕ) (bit : Fin (2 ^ wordBits)) (used : claim.weight index bit ≠ 0) :
    MachineProofs.native source.sourceId ∧
      MachineProofs.sourceBit record source.sourceId bit = claim.source.read record bit := by
  have scalar := endpoint_flags stage split shape draws batch (nativeShape := nativeShape)
    output claim mem
  cases h : claim.source with
  | word field =>
    rw [h] at route
    cases field <;> simp [MSource.router, RecordSource.router] at route <;> subst source <;>
      exact ⟨trivial, by simp only [MachineProofs.sourceBit, CycleSource.sourceId, MSource.read,
        MRecord.word, BitVec.testBit_toNat]⟩
  | flag field =>
    have zero := scalar field h index bit used
    rw [h] at route
    cases field <;> simp [MSource.router, RecordSource.router] at route <;> subst source <;>
      simp [MachineProofs.native, MachineProofs.sourceBit, CycleSource.sourceId, MSource.read,
        MRecord.flag, zero]
  | digit chunk =>
    rw [h] at route
    obtain rfl := Option.some.inj route
    refine ⟨trivial, ?_⟩
    let digit := record.position.val / 2 ^ (3 * chunk.val) % 8
    change (if bit.val = digit then (1 : F128) else 0) =
      if digit = bit.val then 1 else 0
    by_cases equal : bit.val = digit
    · rw [ite_eq_left equal, ite_eq_left equal.symm]
    · rw [ite_eq_right equal, ite_eq_right (Ne.symm equal)]

end BinaryJoltQed.Piop.Composition
