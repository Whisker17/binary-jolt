import BinaryJoltQed.Piop.Integer.Records.Proofs.DrawTests
import BinaryJoltQed.Piop.Integer.Records.Proofs.Sparse

/-!
# Linear batches on disjoint intervals of the draw vector

The verifier checks decoder and auxiliary claims by taking linear combinations with separate
ranges of coefficients from one draw.
-/

noncomputable section
namespace BinaryJoltQed.Piop.Integer.Records.DrawProof

variable {n d start m : ℕ}

/-- A linear batch detects each coordinate by assigning it the corresponding unit vector. -/
private theorem batch (fit : start + m ≤ n) (degree : 0 < m → 1 ≤ d)
    (values actual : Fin m → SparseField) :
    Test d (∀ i, values i = actual i) (fun x : Fin n → SparseField =>
      (∑ i, drawAt x (start + i.val) * actual i) = ∑ i, drawAt x (start + i.val) * values i) := by
  have linear (v : Fin m → SparseField) :
      Low d (fun x : Fin n → SparseField => ∑ i, drawAt x (start + i.val) * v i) := by
    apply Low.sum
    intro i
    exact ((Low.draw _).scale _).mono (degree (Nat.zero_lt_of_lt i.isLt))
  refine Test.eq (linear actual) (linear values) (fun _ => Iff.rfl) ?_
  constructor
  · intro h x
    simp only [h]
  · intro h i
    let x : Fin n → SparseField := fun j => if j.val = start + i.val then 1 else 0
    have at_j (j : Fin m) : drawAt x (start + j.val) = if j = i then 1 else 0 := by
      simp [drawAt, x, show start + j.val < n by omega, Fin.ext_iff]
    simpa [at_j] using (h x).symm

/-- The auxiliary summand has the same sum as the batch with honest claim values. -/
theorem auxiliary_test (a : AuxiliaryShape) (table : ℕ → SparseField)
    (values : Fin a.claimCount → SparseField) (fit : start + a.claimCount ≤ n) (degree : 1 ≤ d) :
    Test d (∀ i, values i = ∑ s ∈ Finset.range (2 ^ a.variableCount), a.weight i s * table s)
      (fun x : Fin n → SparseField => MemberClaimHolds (auxiliaryMember a table
        (fun c => drawAt x (start + c.val)) values)) := by
  let actual := fun i => ∑ s ∈ Finset.range (2 ^ a.variableCount), a.weight i s * table s
  refine (batch fit (fun _ => degree) values actual).congr Iff.rfl ?_
  intro x
  have eq := auxiliaryMember_claimHolds a table actual (fun _ => rfl)
    (fun i => drawAt x (start + i.val))
  unfold MemberClaimHolds at eq ⊢
  exact ⟨fun h => eq.symm.trans h, fun h => eq.trans h⟩

/-- Enumerating a list with positions gives a sum over its finite index type. -/
private theorem zip_sum {α : Type} (xs : List α) (f : α × ℕ → SparseField) :
    (xs.zipIdx.map f).sum = ∑ i : Fin xs.length, f (xs[i], i.val) := by
  have scan : xs.zipIdx = (List.finRange xs.length).map (fun i => (xs[i], i.val)) := by
    apply List.ext_getElem <;> simp [List.getElem_zipIdx]
  rw [scan, List.map_map, ← List.sum_toFinset _ (List.nodup_finRange _)]
  simp

variable (s : SparseShape)

/-- Forgetting indices gives precisely the decoder pieces counted in the draw schedule. -/
theorem indexed_length (op : MOpcode) :
    (s.indexedPiecesOf op).length = (s.piecesOf op).length := by
  have scan : (List.finRange s.decoderPieces.length).map s.decoderPieces.get = s.decoderPieces := by
    apply List.ext_getElem <;> simp
  have eq : (s.indexedPiecesOf op).map Prod.fst = s.piecesOf op := by
    rw [SparseShape.indexedPiecesOf, List.map_filterMap, SparseShape.piecesOf]
    conv_rhs => rw [← scan]
    generalize List.finRange s.decoderPieces.length = xs
    induction xs with
    | nil => rfl
    | cons i xs ih =>
      simp at ih
      by_cases h : s.decoderPieces[i.val].opcode = op <;> simp [h, ih]
  exact (List.length_map _).symm.trans (congrArg List.length eq)

/-- A listed ordinal belongs to the requested opcode, and every such ordinal is listed. -/
theorem indexed_mem (op : MOpcode) (j : Fin s.decoderPieces.length) :
    s.decoderPieces[j].opcode = op ↔ ∃ i : Fin (s.indexedPiecesOf op).length,
      (s.indexedPiecesOf op)[i].2 = j := by
  constructor
  · intro h
    have mem : (s.decoderPieces[j], j) ∈ s.indexedPiecesOf op :=
      List.mem_filterMap.mpr ⟨j, List.mem_finRange _, by simp only [h, ↓reduceIte]⟩
    obtain ⟨i, eq⟩ := List.mem_iff_get.mp mem
    exact ⟨i, congrArg Prod.snd eq⟩
  · rintro ⟨i, rfl⟩
    have mem : (s.indexedPiecesOf op)[i] ∈ s.indexedPiecesOf op := List.getElem_mem _
    obtain ⟨k, _, eq⟩ := List.mem_filterMap.mp mem
    dsimp only at eq
    split at eq
    · next h =>
      rw [← Option.some.inj eq]
      exact h
    · contradiction

/-- The block's honest projections and claimed values use the same ordered coefficients. -/
theorem decoder_test (input : PrologueInput s) (op : MOpcode) (hd : SparseShape.hasDecoder op)
    (m live : ℕ) (r : ℕ → MRecord) (fit : start + (s.indexedPiecesOf op).length ≤ n)
    (degree : 0 < (s.indexedPiecesOf op).length → 1 ≤ d) :
    Test d (∀ j : Fin s.decoderPieces.length, s.decoderPieces[j].opcode = op →
      input.decoderValues j = decoderProjection op m r (input.piece j))
      (fun x : Fin n → SparseField => MemberClaimHolds (decoderMember op m r
        ((s.indexedPiecesOf op).zipIdx.map fun e =>
          (input.piece e.1.2, drawAt x (start + e.2), input.decoderValues e.1.2)) live)) := by
  let ps := s.indexedPiecesOf op
  let ord := fun i : Fin ps.length => ps[i].2
  have owns (i : Fin ps.length) : s.decoderPieces[ord i].opcode = op :=
    (indexed_mem s op _).mpr ⟨i, rfl⟩
  refine (batch fit degree (fun i => input.decoderValues (ord i))
    (fun i => decoderProjection op m r (input.piece (ord i)))).congr ?_ ?_
  · constructor
    · exact fun h i => h _ (owns i)
    · intro h j hj
      obtain ⟨i, rfl⟩ := (indexed_mem s op j).mp hj
      exact h i
  · intro x
    let pieces := ps.zipIdx.map fun e =>
      (input.piece e.1.2, drawAt x (start + e.2), input.decoderValues e.1.2)
    have matchOp : ∀ p ∈ pieces, p.1.opcode = op := by
      unfold pieces
      rw [List.forall_mem_map, List.forall_mem_zipIdx']
      exact fun i hi => owns ⟨i, hi⟩
    change cubeSum (decoderMember op m r pieces).summand =
      (pieces.map fun p => p.2.1 * p.2.2).sum ↔ _
    rw [decoderMember_cubeSum op (by simpa [SparseShape.hasDecoder] using hd) m r pieces matchOp]
    simp only [pieces, List.map_map, zip_sum]
    rfl

end BinaryJoltQed.Piop.Integer.Records.DrawProof
