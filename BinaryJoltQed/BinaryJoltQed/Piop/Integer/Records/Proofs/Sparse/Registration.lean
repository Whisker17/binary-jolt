import BinaryJoltQed.Piop.Integer.Records.Proofs.Sparse.Reports

/-!
# Linear sign checks and ordered registration of the hosted members

Registration preserves the sign checks and the ordered member reports when it groups the pending
claims by destination.
-/

namespace BinaryJoltQed.Piop.Integer.Records.SparseProof

/-- The sign-extension residual on one record. -/
private def signRow (s : ℕ) (y : Fin 6 → SparseField) (a : MRecord) : SparseField :=
  ∑ j ∈ (Finset.range 64).filter (s < ·), cubeWeight y j *
    (boolField (a.rd.getLsbD j) + boolField (a.rd.getLsbD s))

/-- The extra sign weight supplies one copy of the sign for each upper bit. -/
private theorem sign_row (s : ℕ) (hs : s < 64) (y : Fin 6 → SparseField) (a : MRecord) :
    let upper := ∑ j ∈ (Finset.range 64).filter (s < ·), cubeWeight y j
    (∑ j : Fin 64, (if j.val = s then upper else if s < j.val then cubeWeight y j else 0) *
      columnBit a j (.word .rd)) = signRow s y a := by
  intro upper
  let v := fun j => boolField (a.rd.getLsbD j)
  have split (j : Fin 64) :
      (if j.val = s then upper else if s < j.val then cubeWeight y j else 0) *
          columnBit a j (.word .rd) =
        (if j.val = s then upper else 0) * v j +
        (if s < j.val then cubeWeight y j * v j else 0) := by
    by_cases eq : j.val = s <;> simp [eq, columnBit, MRecord.word, BitVec.testBit_toNat, v, ite_mul]
  simp only [split, Finset.sum_add_distrib]
  rw [single_bit (fun j => v j) hs, ← Finset.sum_range
    (fun j => if s < j then cubeWeight y j * v j else 0), ← Finset.sum_filter, add_comm]
  simp only [upper, signRow, v, mul_add, Finset.sum_add_distrib, Finset.sum_mul]

/-- A public dummy has a constant destination bit throughout the word. -/
private theorem dummy_row (op : MOpcode) (s : ℕ) (hs : s < 64) (y : Fin 6 → SparseField) :
    signRow s y (dummyRecord op) = 0 := by
  apply Finset.sum_eq_zero
  intro j hj
  have lt := Finset.mem_range.mp (Finset.mem_filter.mp hj).1
  apply mul_eq_zero_of_right
  apply (bits_eq _ _).mpr
  unfold dummyRecord
  cases op.shape <;> simp only [BitVec.getLsbD_allOnes,
    decide_eq_true lt, decide_eq_true hs] <;> simp

/-- Linear registration drops exactly the zero residuals on the padded suffix. -/
private theorem registered_sign {o : SparseOracle} {b : Block} {r : ℕ → MRecord}
    (read : BlockRead o b r) (s : ℕ) (hs : s < 64) (x : Fin b.logCapacity → SparseField)
    (y : Fin 6 → SparseField) :
    (registerSignExtension b.opcode b.records s x y).Holds o ↔
      signExtensionClaim s b.logCapacity r x y = 0 := by
  have live : (∑ i ∈ Finset.range b.records, cubeWeight x i * signRow s y (r i)) =
      signExtensionClaim s b.logCapacity r x y := by
    change _ = ∑ i : Fin (2 ^ b.logCapacity), cubeWeight x i * signRow s y (r i)
    rw [← Finset.sum_range (fun i => cubeWeight x i * signRow s y (r i))]
    apply Finset.sum_subset (Finset.range_mono read.fit)
    intro i _ outside
    rw [read.padding i (not_lt.mp (mt Finset.mem_range.mpr outside)), dummy_row _ _ hs, mul_zero]
  simp only [registerSignExtension, SparsePending.Holds]
  rw [← live, eq_comm]
  apply iff_of_eq
  apply congrArg (· = 0)
  apply Finset.sum_congr rfl
  intro i hi
  simp only [read.live i (Finset.mem_range.mp hi), mul_assoc, ← Finset.mul_sum]
  exact congrArg (cubeWeight x i * ·) (sign_row s hs y (r i))

/-- An enabled sign-extension bit lies in the destination word. -/
private theorem sign_index (op : MOpcode) (s : ℕ) (h : op.integerClass.signExtension = some s) :
    s < 64 := by
  rcases op with op | op <;> cases op <;>
    simp [MOpcode.integerClass, MOpcode.width, MOpcode.shape, Shape.integerClass] at h <;> omega

/-- The sign registration and claim scans visit exactly the same enabled blocks. -/
private theorem signs {s : SparseShape} {src : SparseSources s} {o : SparseOracle}
    (fits : ∀ b ∈ s.blocks, b.records ≤ 2 ^ b.logCapacity)
    (agree : o.Agrees s src) (x : Fin s.drawCount → SparseField) :
    (∀ c ∈ s.signRegistrations x, c.Holds o) ↔
      ∀ v ∈ s.signExtensionClaims src x, v = 0 := by
  constructor
  · intro all v hv
    obtain ⟨i, hi, atBlock⟩ := List.mem_flatMap.mp hv
    split at atBlock
    · contradiction
    · rename_i b hb
      split at atBlock
      · contradiction
      · rename_i bit enabled
        rw [List.mem_singleton] at atBlock
        subst v
        have read := read_block agree hb (fits b (List.mem_of_getElem? hb))
        apply (registered_sign read bit (sign_index _ _ enabled) _ _).mp
        apply all
        exact List.mem_filterMap.mpr ⟨i, hi, by simp [hb, enabled]⟩
  · intro all c hc
    obtain ⟨i, hi, atBlock⟩ := List.mem_filterMap.mp hc
    cases hb : s.blocks[i]? with
    | none => simp [hb] at atBlock
    | some b =>
      cases enabled : b.opcode.integerClass.signExtension with
      | none => simp [hb, enabled] at atBlock
      | some bit =>
        simp [hb, enabled] at atBlock
        subst c
        have read := read_block agree hb (fits b (List.mem_of_getElem? hb))
        apply (registered_sign read bit (sign_index _ _ enabled) _ _).mpr
        apply all
        exact List.mem_flatMap.mpr ⟨i, hi, by simp [hb, enabled]⟩

/-- Reading both parts of a partition in reverse order preserves a universal check. -/
private theorem partition_all (A : Prop) {α : Type} (p : α → Bool) (xs : List α) (P : α → Prop) :
    ((A ∧ ∀ x ∈ (xs.partition p).2, P x) ∧ ∀ x ∈ (xs.partition p).1, P x) ↔
    A ∧ ∀ x ∈ xs, P x := by
  rw [and_assoc]
  apply and_congr_right
  intro _
  simp only [List.partition_eq_filter_filter, List.mem_filter]
  constructor
  · rintro ⟨no, yes⟩ x hx
    cases h : p x
    · exact no x ⟨hx, by simp [h]⟩
    · exact yes x ⟨hx, h⟩
  · exact fun all => ⟨fun x hx => all x hx.1, fun x hx => all x hx.1⟩

/-- The three stable partitions preserve every member check alongside the sign claims. -/
private theorem pending_iff {bundle : Interactive.OracleBundle} {shapes : List Hosted.MemberShape}
    (host : SparseHost bundle shapes) (s : SparseShape) (x : Fin s.drawCount → SparseField)
    {rounds : ℕ} (point : Fin rounds → SparseField) (v : SparseHost.Reports shapes)
    (o : SparseOracle) :
    (∀ c ∈ host.pending s x point v, c.Holds o) ↔
      (∀ c ∈ s.signRegistrations x, c.Holds o) ∧
      ∀ i, ∀ c ∈ host.register i (Hosted.tailPoint (shapes.get i).windowLength point) (v i),
        c.Holds o := by
  simp only [SparseHost.pending, List.forall_mem_append]
  rw [partition_all, partition_all, partition_all]
  simp [List.mem_flatMap, forall_comm (α := SparsePending) (β := Fin shapes.length)]

/-- Realization transports the report checks to host indices and rules out deferrals. -/
theorem registration : SparseRegistrationIff := by
  intro s fits aux bundle sources input draws shapes host realized data o agree
  have honest := reports fits aux agree input draws
  refine ⟨honest, ?_, ?_⟩
  · intro nativeShape native output
    have none : Hosted.deferredMember shapes = none := by
      apply List.find?_eq_none.mpr
      intro i _
      rw [(realized.2 i).1]
      decide
    simp only [Hosted.hostOutputLanguage, Set.mem_ofPred_eq, none, Option.map_none,
      SparseHost.OutputHolds]
  · intro rounds _ point v
    rw [pending_iff, signs fits agree, and_comm]
    apply and_congr_left
    intro _
    apply forall_congr'
    intro i
    have mem : host.memberData data i ∈ s.sparseMembers input (sources data) draws := by
      rw [← realized.1 data]
      exact List.mem_ofFn.mpr ⟨i, rfl⟩
    exact honest _ mem (Hosted.tailPoint (shapes.get i).windowLength point) (v i)

end BinaryJoltQed.Piop.Integer.Records.SparseProof
