import BinaryJoltQed.Piop.Integer.Records.Proofs.LinearTests
import BinaryJoltQed.Piop.Integer.Records.Proofs.RecordTests

/-!
# From local member checks to the sparse relations and Rust's maximum loss

A false sparse relation implies a failed member check, which bounds the soundness error by the
largest individual loss divided by the field size.
-/

noncomputable section
namespace BinaryJoltQed.Piop.Integer.Records.DrawProof

open SparseShape

variable (s : SparseShape) (u : PrologueInput s) (r : SparseSources s)

/-- The maximum includes the initial bound and the budget of every block. -/
private theorem budgets (bs : List ℕ) (a : ℕ) :
    a ≤ bs.foldr max a ∧ ∀ b ∈ bs, b ≤ bs.foldr max a := by
  induction bs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldr_cons]
    refine ⟨le_max_of_le_right ih.1, fun b hb => ?_⟩
    rcases List.mem_cons.mp hb with rfl | h
    · exact le_max_left _ _
    · exact le_max_of_le_right (ih.2 b h)

/-- Each block lies entirely within the challenge and within the loss budget. -/
private theorem block_bounds {i : ℕ} {b : Block} (get : s.blocks[i]? = some b) :
    (s.blockStart i + comparisonDraws b + s.decoderDraws b + signExtensionDraws b ≤ s.drawCount) ∧
    (hasComparison b.opcode → b.logCapacity + 7 ≤ s.prologueLoss) ∧
    (b.opcode.integerClass.signExtension.isSome → b.logCapacity + 6 ≤ s.prologueLoss) := by
  have hb := List.mem_of_getElem? get
  have limit : max (if hasComparison b.opcode then b.logCapacity + 7 else 0)
      (if b.opcode.integerClass.signExtension.isSome then b.logCapacity + 6 else 0) ≤
        s.prologueLoss := (budgets _ _).2 _ (List.mem_map.mpr ⟨_, hb, rfl⟩)
  refine ⟨?_, fun h => ?_, fun h => ?_⟩
  · have mem : b ∈ s.blocks.drop i := List.mem_iff_getElem?.mpr ⟨0, by simpa using get⟩
    have le : s.blockDraws b ≤ ((s.blocks.drop i).map s.blockDraws).sum :=
      List.single_le_sum (fun _ _ => Nat.zero_le _) _ (List.mem_map.mpr ⟨_, mem, rfl⟩)
    have eq := congrArg (fun xs => (xs.map s.blockDraws).sum) (List.take_append_drop i s.blocks)
    simp only [List.map_append, List.sum_append] at eq
    unfold blockStart drawCount sparseDraws
    change comparisonDraws b + s.decoderDraws b + signExtensionDraws b ≤ _ at le
    omega
  · simpa [h] using (le_max_left _ _).trans limit
  · simpa [h] using (le_max_right _ _).trans limit

/-- Every enabled comparison is checked on the entire padded block. -/
private def Compare (i : ℕ) (b : Block) : Prop :=
  ∀ c ∈ b.opcode.integerClass.comparison, ∀ j < 2 ^ b.logCapacity,
    c.Holds b.opcode.width (r.records i j)

/-- Decoder pieces are grouped by the opcode of their unique owner. -/
private def Decode (i : ℕ) (b : Block) : Prop :=
  hasDecoder b.opcode → ∀ j : Fin s.decoderPieces.length, s.decoderPieces[j].opcode = b.opcode →
    u.decoderValues j = decoderProjection b.opcode b.logCapacity (r.records i) (u.piece j)

/-- The sign check is separate from the two hosted members. -/
private def Extend (i : ℕ) (b : Block) : Prop :=
  ∀ bit ∈ b.opcode.integerClass.signExtension, ∀ j < 2 ^ b.logCapacity,
    SignExtended bit (r.records i j).rd

/-- Each W block contributes its linear check at the end of its interval. -/
private def Extended (x : Fin s.drawCount → SparseField) (i : ℕ) (b : Block) : Prop :=
  ∀ bit ∈ b.opcode.integerClass.signExtension,
    let k := s.blockStart i + comparisonDraws b + s.decoderDraws b
    signExtensionClaim bit b.logCapacity (r.records i) (drawRange x k b.logCapacity)
      (drawRange x (k + b.logCapacity) 6) = 0

/-- Each enabled hosted member fits the block interval and the common degree budget. -/
private theorem members {i : ℕ} {b : Block} (get : s.blocks[i]? = some b) :
    Test s.prologueLoss (Compare s r i b ∧ Decode s u r i b)
      (fun x : Fin s.drawCount → SparseField =>
        ∀ a ∈ s.blockMembers u r x i b, MemberClaimHolds a) := by
  obtain ⟨fit, cmp, _⟩ := block_bounds s get
  simp only [blockMembers, List.forall_mem_append]
  apply Test.and
  · cases hc : b.opcode.integerClass.comparison with
    | none =>
      simp [Compare, hasComparison, hc]
      exact Test.fixed True
    | some c =>
      have h : hasComparison b.opcode := by simp [hasComparison, hc]
      simp only [comparisonDraws, h, ↓reduceIte] at fit
      simp [Compare, hc, h]
      exact comparison_test hc (by omega) (cmp h) _ _
  · by_cases hd : hasDecoder b.opcode
    · simp only [decoderDraws, hd, ↓reduceIte] at fit
      simp [Decode, hd]
      apply decoder_test s u b.opcode hd
      · rw [indexed_length]
        omega
      · intro pos
        have ne : s.decoderPieces.isEmpty = false := by
          rw [indexed_length, piecesOf] at pos
          cases h : s.decoderPieces with
          | nil => simp [h] at pos
          | cons => rfl
        unfold prologueLoss
        rw [ne]
        exact (budgets _ _).1
    · simp [Decode, hd]
      exact Test.fixed True

/-- The catalogue only sign-extends from bits within a word. -/
private theorem sign_lt (op : MOpcode) (bit : ℕ) (h : bit ∈ op.integerClass.signExtension) :
    bit < 64 := by
  have eq : op.integerClass.signExtension = if op.width < 64 then some (op.width - 1) else none := by
    rcases op with op | op <;> cases op <;> rfl
  rw [eq] at h
  split at h <;> simp at h
  omega

/-- The remaining coordinates of the block suffice for its sign check. -/
private theorem signs {i : ℕ} {b : Block} (get : s.blocks[i]? = some b) :
    Test s.prologueLoss (Extend s r i b) (fun x => Extended s r x i b) := by
  obtain ⟨fit, _, deg⟩ := block_bounds s get
  unfold Extend Extended
  apply Test.all
  intro bit
  apply Test.all
  intro h
  have someBit : b.opcode.integerClass.signExtension.isSome := Option.isSome_iff_exists.mpr ⟨bit, h⟩
  simp only [signExtensionDraws, someBit, ↓reduceIte] at fit
  exact sign_test (sign_lt _ _ h) (by omega) (deg someBit) _

/-- Distinct opcodes make the owner unique even when sources depend on the block index. -/
private theorem owner_unique (wf : s.WellFormed) {i j : ℕ} {a b : Block}
    (ha : s.blocks[i]? = some a) (hb : s.blocks[j]? = some b) (eq : a.opcode = b.opcode) :
    i = j ∧ a = b := by
  obtain ⟨hi, rfl⟩ := List.getElem?_eq_some_iff.mp ha
  obtain ⟨hj, rfl⟩ := List.getElem?_eq_some_iff.mp hb
  have same : i = j := by
    apply (wf.1.getElem_inj_iff (i := i) (j := j) (hi := by simpa) (hj := by simpa)).mp
    simpa using eq
  subst j
  exact ⟨rfl, rfl⟩

/-- The optional payload uses the suffix of the uniform vector. -/
private def AuxInput (a : AuxiliaryGeometry) (ha : s.auxiliary = some a) : Prop :=
  have hc : s.auxiliaryClaims = a.claimCount := by simp [auxiliaryClaims, ha]
  ∀ c, u.auxiliaryValues (Fin.cast hc.symm c) = ∑ j ∈ Finset.range (2 ^ a.variableCount),
    u.auxiliaryWeight (Fin.cast hc.symm c) j * r.auxiliaryTable j

/-- A present auxiliary commitment contributes just one batched member. -/
private def AuxOutput (x : Fin s.drawCount → SparseField)
    (a : AuxiliaryGeometry) (ha : s.auxiliary = some a) : Prop :=
  have hc : s.auxiliaryClaims = a.claimCount := by simp [auxiliaryClaims, ha]
  MemberClaimHolds (auxiliaryMember ⟨a.variableCount, a.claimCount,
    fun i => u.auxiliaryWeight (Fin.cast hc.symm i)⟩ r.auxiliaryTable
    (fun i => drawAt x (s.sparseDraws + i.val)) (fun i => u.auxiliaryValues (Fin.cast hc.symm i)))

/-- The presence marker supplies both the coefficient count and the unit loss. -/
private theorem payload :
    Test s.prologueLoss (∀ a ha, AuxInput s u r a ha) (fun x => ∀ a ha, AuxOutput s u r x a ha) := by
  apply Test.all
  intro a
  apply Test.all
  intro ha
  have hc : s.auxiliaryClaims = a.claimCount := by simp [auxiliaryClaims, ha]
  refine auxiliary_test ⟨a.variableCount, a.claimCount,
    fun i => u.auxiliaryWeight (Fin.cast hc.symm i)⟩ r.auxiliaryTable
    (fun i => u.auxiliaryValues (Fin.cast hc.symm i)) ?_ ?_
  · simp [drawCount, hc]
  · unfold prologueLoss
    simp only [ha, Option.isNone_some, Bool.and_false, Bool.false_eq_true, ↓reduceIte]
    exact (budgets _ _).1

/-- Grouping by block changes neither the slot checks nor the projection equations. -/
private theorem before (wf : s.WellFormed) :
    s.SparseRelationsHold u r ↔
      (∀ i b, s.blocks[i]? = some b → (Compare s r i b ∧ Decode s u r i b) ∧ Extend s r i b) ∧
      ∀ a ha, AuxInput s u r a ha := by
  constructor
  · rintro ⟨slots, pieces, aux⟩
    refine ⟨?_, aux⟩
    intro i b get
    refine ⟨⟨fun c hc j hj => (slots i b get j hj).1 c hc, ?_⟩,
      fun bit hbit j hj => (slots i b get j hj).2 bit hbit⟩
    intro _ k hk
    obtain ⟨j, a, gj, op, _, eq⟩ := pieces k
    obtain ⟨rfl, rfl⟩ := owner_unique s wf gj get (op.trans hk)
    exact eq
  · rintro ⟨blocks, aux⟩
    refine ⟨?_, ?_, aux⟩
    · intro i b get j hj
      have checks := blocks i b get
      exact ⟨fun c hc => checks.1.1 c hc j hj, fun bit hb => checks.2 bit hb j hj⟩
    · intro k
      obtain ⟨hd, b, hb, eq⟩ := wf.2.1 s.decoderPieces[k] (List.getElem_mem _)
      obtain ⟨i, get⟩ := List.mem_iff_getElem?.mp hb
      have dec : hasDecoder b.opcode := eq.symm ▸ hd
      exact ⟨i, b, get, eq, dec, (blocks i b get).1.2 dec k eq.symm⟩

/-- Flattening per-block output lists is equivalent to checking every successful lookup. -/
private theorem scan {α : Type} (bs : List Block) (f : ℕ → Block → List α) (P : α → Prop) :
    (∀ a ∈ (List.range bs.length).flatMap (fun i => match bs[i]? with
      | none => []
      | some b => f i b), P a) ↔
    ∀ i b, bs[i]? = some b → ∀ a ∈ f i b, P a := by
  rw [List.forall_mem_flatMap]
  constructor
  · intro all i b get
    have at_i := all i (List.mem_range.mpr (List.getElem?_eq_some_iff.mp get).choose)
    rwa [get] at at_i
  · intro all i hi
    have get := List.getElem?_eq_getElem (l := bs) (List.mem_range.mp hi)
    rw [get]
    exact all i _ get

/-- Reading the concatenated members and the sign checks in the same block order. -/
private theorem after (x : Fin s.drawCount → SparseField) :
    s.SparseClaimsHold u r x ↔
      (∀ i b, s.blocks[i]? = some b →
        (∀ m ∈ s.blockMembers u r x i b, MemberClaimHolds m) ∧ Extended s r x i b) ∧
      ∀ a ha, AuxOutput s u r x a ha := by
  unfold SparseClaimsHold sparseMembers signExtensionClaims
  let signList (i : ℕ) (b : Block) :=
    match b.opcode.integerClass.signExtension with
        | none => []
        | some bit =>
          let k := s.blockStart i + comparisonDraws b + s.decoderDraws b
          [signExtensionClaim bit b.logCapacity (r.records i) (drawRange x k b.logCapacity)
            (drawRange x (k + b.logCapacity) 6)]
  erw [List.forall_mem_append, scan s.blocks (s.blockMembers u r x) MemberClaimHolds,
    scan s.blocks signList (fun y => y = 0)]
  have sign (i : ℕ) (b : Block) :
      (∀ y ∈ signList i b, y = 0) ↔ Extended s r x i b := by
    cases h : b.opcode.integerClass.signExtension <;> simp [signList, Extended, h]
  simp only [sign, forall_and]
  rw [and_right_comm]
  apply and_congr_right
  intro _
  split
  · next h => simp [h]
  · next a h =>
    simp only [List.forall_mem_singleton]
    constructor
    · intro holds b hb
      obtain rfl := Option.some.inj (h.symm.trans hb)
      exact holds
    · exact fun all => all a h

/-- A false sparse relation fixes a single failed member, regardless of the number of blocks. -/
theorem relations (wf : s.WellFormed) :
    Test s.prologueLoss (s.SparseRelationsHold u r) (s.SparseClaimsHold u r) := by
  refine Test.congr ?_ (before s u r wf) (after s u r)
  refine Test.and ?_ (payload s u r)
  apply Test.all
  intro i
  apply Test.all
  intro b
  apply Test.all
  intro get
  exact (members s u r get).and (signs s r get)

end BinaryJoltQed.Piop.Integer.Records.DrawProof
