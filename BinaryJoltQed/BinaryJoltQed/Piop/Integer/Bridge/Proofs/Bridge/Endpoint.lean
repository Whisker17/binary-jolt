import BinaryJoltQed.Piop.Integer.Bridge.Proofs.CommittedFront
import BinaryJoltQed.Piop.Integer.Proofs.Endpoint.Front

/-!
# Native endpoints of the common integer placement

Reindexing the live records by opcode and removing the public padding gives exactly the
normalized and sparse native claims that the bridge registers.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge.MachineProofs

open Interactive Verifier.Transcript Records Protocol Protocol.Tables

variable {O : OracleBundle} {view : BridgeView O} {data : O.Data}
  (witness : ArithmeticWitness view) (hot : view.pointer.OneHot view.live data)
  (positions : PositionSelected (fieldTable (view.trace data)))

/-- The live records of each sparse class fit its rounded reservation.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::m_blocks` -/
private lemma block_size (b : Block) (hb : b ∈ witness.sparse.blocks) :
    b.records = witness.layout.counts b.opcode ∧ b.records ≤ 2 ^ b.logCapacity := by
  rw [witness.blocks, MLayout.classBlocks] at hb
  obtain ⟨op, _, rfl⟩ := List.mem_map.mp hb
  exact ⟨rfl, (witness.admitted.live_le op).trans (Nat.le_pow_clog (by decide) _)⟩

/-- Removing the constant suffix of a block adds exactly the omitted mass. -/
private lemma pad_sum {n : ℕ} (point : Fin n → F128) {live : ℕ} (h : live ≤ 2 ^ n)
    (f : ℕ → F128) (dummy : F128) :
    (∑ i : Fin (2 ^ n), cubeWeight point i * (if i.val < live then f i else dummy)) =
      (∑ i ∈ Finset.range live, cubeWeight point i * f i) + (1 + liveMass point live) * dummy := by
  have liveSum : (∑ i : Fin (2 ^ n), if i.val < live then cubeWeight point i * f i else 0) =
      ∑ i ∈ Finset.range live, cubeWeight point i * f i := by
    rw [Fin.sum_univ_eq_sum_range (fun i => if i < live then cubeWeight point i * f i else 0),
      ← Finset.sum_filter]
    congr 1
    ext i
    simp only [Finset.mem_range, Finset.mem_filter]
    omega
  rw [← liveSum, liveMass_eq_sum point h, ← sum_cubeWeight point, ← Finset.sum_add_distrib,
    Finset.sum_mul, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  split <;> simp [CharTwo.add_self_eq_zero]

include hot positions in
/-- A sparse endpoint checks the full padded opening after adding the public dummy suffix. -/
private lemma sparse_iff (b : Block) (hb : b ∈ witness.sparse.blocks)
    (src : SourceId) (ok : native src) (point : Fin b.logCapacity → F128) (w : Fin 64 → F128)
    (value dummy : F128) (f : MRecord → F128)
    (hf : ∀ r, (∑ bit, w bit * sourceBit r src bit) = f r) (hd : f (dummyRecord b.opcode) = dummy) :
    endpointHolds view data (sparseEndpoint b src point w value dummy) ↔
      value = ∑ i : Fin (2 ^ b.logCapacity), cubeWeight point i *
        f (recordAt witness.layout.counts (witness.live data) b.opcode i) := by
  obtain ⟨count, cap⟩ := block_size witness b hb
  rw [endpoint_iff witness hot positions _ ok]
  simp only [sparseEndpoint, ← count, recordAt, apply_ite f, hd]
  rw [pad_sum point cap (fun i => f (witness.live data b.opcode i)) dummy]
  have sum : (∑ i ∈ Finset.range b.records, ∑ bit,
      (if i < 2 ^ b.logCapacity then cubeWeight point i * w bit else 0) *
        sourceBit (witness.live data b.opcode i) src bit) =
      ∑ i ∈ Finset.range b.records, cubeWeight point i * f (witness.live data b.opcode i) := by
    refine Finset.sum_congr rfl fun i hi => ?_
    simp only [ite_eq_left ((Finset.mem_range.mp hi).trans_le cap), mul_assoc,
      ← Finset.mul_sum, hf]
  erw [sum]
  constructor <;> intro eq
  · rw [← eq, add_assoc, CharTwo.add_self_eq_zero, add_zero]
  · rw [eq, add_assoc, CharTwo.add_self_eq_zero, add_zero]

/-- The scalar read at a zero-dimensional point has unit mass. -/
private lemma scalar_joint {n : ℕ} (p : Fin n → F128) (y : Fin 0 → F128)
    (f : ℕ → F128) :
    jointAt p y (fun i _ => f i) = ∑ i : Fin (2 ^ n), cubeWeight p i * f i := by
  simp [jointAt, cubeWeight]

/-- A signed comparison complements its divisor exactly under the divisor's sign. -/
private lemma key_bit (op : MOpcode) (r : MRecord) (h : SparseShape.hasComparison op = true)
    (bit : Fin 64) :
    boolField (((comparisonOf op).right.view.value op.width r).testBit bit.val) =
      if bit.val < op.width then boolField (r.rs2.getLsbD bit.val) +
        (if (comparisonOf op).target = .signedDivisor then boolField (signOf op.width r.rs2.toNat) else 0)
      else 0 := by
  have kind : (comparisonOf op).right =
      if (comparisonOf op).target = .signedDivisor then .complement .rs2 .rs2 else .word .rs2 := by
    rcases op with op | op <;> cases op <;> first | rfl | contradiction
  rw [kind]
  have hb : bit.val < 64 := bit.isLt
  by_cases signed : (comparisonOf op).target = .signedDivisor
  · rw [ite_eq_left signed, ite_eq_left signed]
    change boolField (((if signOf op.width r.rs2.toNat then r.rs2.toNat ^^^ (2 ^ 64 - 1)
      else r.rs2.toNat) % 2 ^ op.width).testBit bit) = _
    rw [Nat.testBit_mod_two_pow]
    by_cases width : bit.val < op.width
    · rw [ite_eq_left width]
      by_cases neg : signOf op.width r.rs2.toNat = true
      · rw [ite_eq_left neg, neg, Nat.testBit_xor, Nat.testBit_two_pow_sub_one]
        simp [width, hb, BitVec.testBit_toNat]
        exact
          (ofBool_xor (R := F128) (r.rs2.getLsbD bit) true)
      · rw [ite_eq_right neg, Bool.eq_false_iff.mpr neg]
        simp [width, boolField, BitVec.testBit_toNat]
    · simp [width, boolField]
  · by_cases width : bit.val < op.width <;>
      simp [signed, ComparisonKey.view, ViewKind.value, MRecord.word, truncate,
        Nat.testBit_mod_two_pow, width, boolField, BitVec.testBit_toNat]

/-- Truncation keeps the low bits, adding the sign to each one for a signed key. -/
private lemma key_sum (op : MOpcode) (point : Fin 6 → F128) (w : BitVec 64) (sign : Prop)
    [Decidable sign] (he : sign ↔ (comparisonOf op).target = .signedDivisor) :
    (∑ bit, divisorWeights op point bit * boolField (w.getLsbD bit)) =
    ∑ bit : Fin 64, cubeWeight point bit *
      (if bit.val < op.width then boolField (w.getLsbD bit.val) +
        (if sign then boolField (signOf op.width w.toNat) else 0) else 0) := by
  have hw : op.width ≤ 64 := by cases op <;> simp [MOpcode.width]
  have hs : op.width - 1 < 64 := by omega
  have mass : (∑ i : Fin 64, if i.val < op.width then cubeWeight point i else 0) =
      ∑ i ∈ Finset.range op.width, cubeWeight point i := (liveMass_eq_sum point hw).symm
  have single (c : F128) :
      (∑ bit : Fin 64, (if bit.val = op.width - 1 then c else 0) * boolField (w.getLsbD bit)) =
        c * boolField (signOf op.width w.toNat) := by
    rw [Finset.sum_eq_single (⟨op.width - 1, hs⟩ : Fin 64)]
    · rw [ite_eq_left rfl]
      rfl
    · exact fun b _ ne => by rw [ite_eq_right (fun e => ne (Fin.ext e)), zero_mul]
    · simp
  by_cases signed : sign
  · simp only [divisorWeights, he.mp signed, true_and, signed, ↓reduceIte, add_mul, Finset.sum_add_distrib]
    rw [single, ← mass, Finset.sum_mul, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    split <;> simp [mul_add]
  · simp [divisorWeights, mt he.mpr signed, signed, ite_mul, mul_ite]

/-- The divisor weights give the right-key opening at the chosen bit or position point. -/
private lemma right_key (op : MOpcode) (h : SparseShape.hasComparison op = true)
    (point : Fin 6 → F128) (r : MRecord) :
    (∑ bit, divisorWeights op point bit * sourceBit r .rs2 bit) =
      ∑ bit : Fin 64, cubeWeight point bit *
        boolField (((comparisonOf op).right.view.value op.width r).testBit bit) := by
  simp only [sourceBit, key_bit op r h]
  exact key_sum op point _ _ Iff.rfl

/-- For unsigned remainder the destination is the left comparison key. -/
private lemma left_key (op : MOpcode) (h : op.shape = .remu)
    (point : Fin 6 → F128) (r : MRecord) :
    (∑ bit, divisorWeights op point bit * sourceBit r .rdOut bit) =
      ∑ bit : Fin 64, cubeWeight point bit *
        boolField (((comparisonOf op).left.view.value op.width r).testBit bit) := by
  have hl : (comparisonOf op).left = .word .rd ∧ (comparisonOf op).target = .divisor := by
    rcases op with op | op <;> cases op <;> first | exact ⟨rfl, rfl⟩ | contradiction
  simp only [sourceBit, key_sum op point _ ((comparisonOf op).target = .signedDivisor) Iff.rfl,
    hl.1, hl.2, ComparisonKey.view, ViewKind.value, MRecord.word, truncate, Nat.testBit_mod_two_pow]
  refine Finset.sum_congr rfl fun i _ => ?_
  by_cases hi : i.val < op.width <;>
    simp [hi, boolField, BitVec.testBit_toNat]

/-- The dummy record has zero comparison keys, positions and divisor sign. -/
private lemma dummy_fields (op : MOpcode) :
    (dummyRecord op).position = 0 ∧ (dummyRecord op).rs2 = 0 ∧
    (dummyRecord op).keysDiffer = false ∧
    (SparseShape.hasComparison op = true → (dummyRecord op).zeroDivisor = true) ∧
    (op.shape = .remu → (dummyRecord op).rd = 0) := by
  rcases op with op | op <;> cases op <;> decide

include hot positions in
/-- Each comparison endpoint checks its original padded opening, in wire order. -/
private lemma comparison_iff (b : Block) (hb : b ∈ witness.sparse.blocks) (o : BlockOpenings b)
    (h : SparseShape.hasComparison b.opcode = true) :
    let r := recordAt witness.layout.counts (witness.live data) b.opcode
    let member := comparisonMember b.opcode b.logCapacity r 0 0 0 0 b.records
    let check (i : Fin 8) := o.comparisonValues i = drawAt (member.endpoints o.comparisonPoint) i.val
    (∀ e ∈ comparisonEndpoints b o, endpointHolds view data e) ↔
      (b.opcode.shape = .remu → check 0) ∧ check 1 ∧ check 2 ∧ check 5 ∧ check 6 ∧
      ((comparisonOf b.opcode).target = .signedDivisor → check 7) := by
  intro r member check
  have minimum : 7 ≤ member.endpointCount := by
    change 7 ≤ (comparisonOf b.opcode).target.endpointCount
    cases (comparisonOf b.opcode).target <;> decide
  have atIndex (i : Fin 8) (bound : i.val < member.endpointCount) :
      check i ↔ o.comparisonValues i = member.endpoints o.comparisonPoint ⟨i.val, bound⟩ := by
    simp only [check, drawAt, dite_eq_left bound]
  let p := subPoint o.comparisonPoint 12 b.logCapacity
  let x := subPoint o.comparisonPoint 0 6
  let y := subPoint o.comparisonPoint 6 6
  let scalar (i : Fin 64) : F128 := if i = 0 then 1 else 0
  have hd := dummy_fields b.opcode
  have right (t : Fin 6 → F128) (v : F128) :
      endpointHolds view data (sparseEndpoint b .rs2 p (divisorWeights b.opcode t) v 0) ↔
        v = jointAt p t (fun i j => boolField
          (((comparisonOf b.opcode).right.view.value b.opcode.width (r i)).testBit j)) := by
    rw [sparse_iff witness hot positions b hb .rs2 trivial p _ v 0 _ (right_key b.opcode h t)]
    · simp only [jointAt, Finset.mul_sum, mul_assoc]
      rfl
    · rw [← right_key _ h t]
      simp [sourceBit, hd.2.1, boolField]
  have left (hl : b.opcode.shape = .remu) :
      endpointHolds view data (sparseEndpoint b .rdOut p (divisorWeights b.opcode x)
        (o.comparisonValues 0) 0) ↔ check 0 := by
    rw [sparse_iff witness hot positions b hb .rdOut trivial p _ _ 0 _ (left_key b.opcode hl x)]
    · rw [atIndex 0 (lt_of_lt_of_le (by decide) minimum)]
      change _ ↔ _ = jointAt p x (comparisonSource b.opcode r 0)
      simp only [jointAt, comparisonSource, Finset.mul_sum, mul_assoc]
      rfl
    · rw [← left_key _ hl x]
      simp [sourceBit, hd.2.2.2.2 hl, boolField]
  have keys : endpointHolds view data (sparseEndpoint b .keysDiffer p scalar
      (o.comparisonValues 5) 0) ↔ check 5 := by
    rw [sparse_iff witness hot positions b hb .keysDiffer trivial p _ _ 0
      (fun a => boolField a.keysDiffer) (by simp [scalar, sourceBit]) (by simp [hd.2.2.1, boolField])]
    rw [atIndex 5 (lt_of_lt_of_le (by decide) minimum)]
    change _ ↔ _ = jointAt p (subPoint y 0 0) (comparisonSource b.opcode r 5)
    rw [comparisonSource, scalar_joint]
  have flag : endpointHolds view data (sparseEndpoint b .shouldBranch p scalar
      (o.comparisonValues 6) 1) ↔ check 6 := by
    rw [sparse_iff witness hot positions b hb .shouldBranch trivial p _ _ 1
      (fun a => boolField a.zeroDivisor) (by simp [scalar, sourceBit])
      (by simp [hd.2.2.2.1 h, boolField])]
    rw [atIndex 6 (lt_of_lt_of_le (by decide) minimum)]
    change _ ↔ _ = jointAt p (subPoint y 0 0) (comparisonSource b.opcode r 6)
    rw [comparisonSource, scalar_joint]
  have sign (signed : (comparisonOf b.opcode).target = .signedDivisor) :
      endpointHolds view data (sparseEndpoint b .rs2 p
      (fun bit => if bit.val = b.opcode.width - 1 then 1 else 0) (o.comparisonValues 7) 0) ↔
      check 7 := by
    rw [sparse_iff witness hot positions b hb .rs2 trivial p _ _ 0
      (fun a => boolField (signOf b.opcode.width a.rs2.toNat))]
    · have bound : (7 : Fin 8).val < member.endpointCount := by
        change 7 < (comparisonOf b.opcode).target.endpointCount
        rw [signed]
        decide
      rw [atIndex 7 bound]
      change _ ↔ _ = jointAt p (subPoint y 0 0) (comparisonSource b.opcode r 7)
      rw [comparisonSource, scalar_joint]
    · intro a
      have hs : b.opcode.width - 1 < 64 := by cases b.opcode <;> simp [MOpcode.width]
      rw [Finset.sum_eq_single (⟨b.opcode.width - 1, hs⟩ : Fin 64)]
      · rw [ite_eq_left rfl, one_mul, sourceBit]
        rfl
      · exact fun i _ ne => by rw [ite_eq_right (fun e => ne (Fin.ext e)), zero_mul]
      · simp
    · simp [hd.2.1, signOf, boolField]
  have first : endpointHolds view data (sparseEndpoint b .rs2 p (divisorWeights b.opcode x)
      (o.comparisonValues 1) 0) ↔ check 1 := by
    rw [atIndex 1 (lt_of_lt_of_le (by decide) minimum)]
    exact right x _
  have second : endpointHolds view data (sparseEndpoint b .rs2 p (divisorWeights b.opcode y)
      (o.comparisonValues 2) 0) ↔ check 2 := by
    rw [atIndex 2 (lt_of_lt_of_le (by decide) minimum)]
    exact right y _
  have optional (condition : Prop) [Decidable condition] (endpoint : PrimitiveEndpoint) :
      (∀ entry ∈ (if condition then [endpoint] else []), endpointHolds view data entry) ↔
        (condition → endpointHolds view data endpoint) := by
    by_cases present : condition <;> simp [present]
  simp only [comparisonEndpoints, List.forall_mem_append, optional, List.forall_mem_singleton,
    List.forall_mem_cons, List.forall_mem_nil, and_true, and_assoc]
  exact and_congr (imp_congr_right left) (and_congr first (and_congr second
    (and_congr keys (and_congr flag (imp_congr_right sign)))))

/-- A one-hot position contributes the equality weight of its selected digit. -/
private lemma position_weight (r : MRecord) (d : Fin 2) (t : Fin 3 → F128) :
    (∑ bit : Fin 64, (if bit.val < 8 then cubeWeight t bit else 0) *
        sourceBit r (.positionOneHot d) bit) =
      cubeWeight t (slice r.position (3 * d.val) 3) := by
  let k := slice r.position (3 * d.val) 3
  have h : k.val < 8 := k.isLt
  rw [Finset.sum_eq_single (⟨k.val, by omega⟩ : Fin 64)]
  · rw [sourceBit, ite_eq_left rfl, mul_one, ite_eq_left h]
  · intro i _ ne
    rw [sourceBit, ite_eq_right (fun e => ne (Fin.ext e)), mul_zero]
  · simp

/-- On the position digit cube only the selected digit has a nonzero summand. -/
private lemma position_digit {n : ℕ} (p : Fin n → F128) (q : Fin 3 → F128)
    (r : ℕ → MRecord) (d : Fin 2) :
    jointAt p q (fun i j => boolField (decide ((slice (r i).position (3 * d.val) 3).val = j))) =
      ∑ i : Fin (2 ^ n), cubeWeight p i * cubeWeight q (slice (r i).position (3 * d.val) 3) := by
  refine Finset.sum_congr rfl fun i _ => ?_
  simp [boolField, Fin.val_inj]

include hot positions in
/-- The two position endpoints are the low and high digit openings. -/
private lemma position_iff (b : Block) (hb : b ∈ witness.sparse.blocks)
    (t : Fin 6 → F128) (p : Fin b.logCapacity → F128) (v : Fin 2 → F128) :
    let r := recordAt witness.layout.counts (witness.live data) b.opcode
    (∀ e ∈ positionEndpoints b t p v, endpointHolds view data e) ↔
      v 0 = jointAt p (subPoint t 0 3) (fun i j => boolField (decide ((r i).position.val % 8 = j))) ∧
      v 1 = jointAt p (subPoint t 3 3) (fun i j => boolField (decide ((r i).position.val / 8 = j))) := by
  intro r
  have both (d : Fin 2) :
      let pt := subPoint t (3 * d.val) 3
      endpointHolds view data (sparseEndpoint b (.positionOneHot d) p
        (fun bit => if bit.val < 8 then cubeWeight pt bit else 0) (v d) (cubeWeight pt 0)) ↔
      v d = jointAt p pt (fun i j => boolField (decide ((slice (r i).position (3 * d.val) 3).val = j))) := by
    intro pt
    rw [position_digit, sparse_iff witness hot positions b hb (.positionOneHot d) trivial p _ _ _
      (fun a => cubeWeight pt (slice a.position (3 * d.val) 3)) (fun a => position_weight a d pt)]
    · simp [(dummy_fields b.opcode).1, slice]
  have low (i : ℕ) : (slice (r i).position (3 * (0 : Fin 2).val) 3).val =
      (r i).position.val % 8 := by simp [slice]
  have high (i : ℕ) : (slice (r i).position (3 * (1 : Fin 2).val) 3).val =
      (r i).position.val / 8 := by simp [slice]; omega
  simp only [positionEndpoints, List.forall_mem_map, List.mem_finRange, true_implies, Fin.forall_fin_two]
  dsimp only at both
  rw [both, both]
  simp only [low, high]
  rfl

/-- The sign weight is the sum of the coefficients of all upper bits. -/
private lemma sign_sum (r : MRecord) (t : Fin 6 → F128) {s : ℕ} (hs : s < 64) :
    (∑ i : Fin 64, (if i.val = s then ∑ b ∈ (Finset.range 64).filter (s < ·), cubeWeight t b
       else if s < i.val then cubeWeight t i else 0) * sourceBit r .rdOut i) =
      ∑ b ∈ (Finset.range 64).filter (s < ·), cubeWeight t b *
        (boolField (r.rd.getLsbD b) + boolField (r.rd.getLsbD s)) := by
  let mass := ∑ b ∈ (Finset.range 64).filter (s < ·), cubeWeight t b
  have eq (i : Fin 64) :
      (if i.val = s then mass else if s < i.val then cubeWeight t i else 0) =
      (if i.val = s then mass else 0) + (if s < i.val then cubeWeight t i else 0) := by
    split <;> simp_all
  change (∑ i : Fin 64, (if i.val = s then mass else if s < i.val then cubeWeight t i else 0) *
    sourceBit r .rdOut i) = _
  simp only [eq, sourceBit, add_mul, mul_add, Finset.sum_add_distrib]
  rw [Finset.sum_eq_single (⟨s, hs⟩ : Fin 64), ite_eq_left rfl, add_comm, ← Finset.sum_mul]
  · congr 1
    simp only [ite_mul, zero_mul]
    rw [Fin.sum_univ_eq_sum_range (fun i => if s < i then cubeWeight t i *
      boolField (r.rd.getLsbD i) else 0), Finset.sum_filter]
  · exact fun i _ ne => by rw [ite_eq_right (fun e => ne (Fin.ext e)), zero_mul]
  · simp

include hot positions in
/-- The normalized sign endpoint tests precisely the sign-extension functional. -/
private lemma sign_iff (b : Block) (hb : b ∈ witness.sparse.blocks) (s : ℕ)
    (hs : b.opcode.integerClass.signExtension = some s)
    (p : Fin b.logCapacity → F128) (t : Fin 6 → F128) :
    endpointHolds view data (sparseEndpoint b .rdOut p (fun bit =>
        if bit.val = s then ∑ upper ∈ (Finset.range 64).filter (s < ·), cubeWeight t upper
        else if s < bit.val then cubeWeight t bit else 0) 0 0) ↔
      signExtensionClaim s b.logCapacity (recordAt witness.layout.counts
        (witness.live data) b.opcode) p t = 0 := by
  have bound : s < 64 := by
    revert hs
    generalize b.opcode = op
    rcases op with op | op <;> cases op <;> intro hs <;> first
      | contradiction
      | have : 31 = s := Option.some.inj hs
        omega
  rw [sparse_iff witness hot positions b hb .rdOut trivial p _ _ _
    (fun r => ∑ j ∈ (Finset.range 64).filter (s < ·), cubeWeight t j *
      (boolField (r.rd.getLsbD j) + boolField (r.rd.getLsbD s))) (fun r => sign_sum r t bound)]
  · exact eq_comm
  · have hd : (dummyRecord b.opcode).rd = 0 ∨ (dummyRecord b.opcode).rd = BitVec.allOnes 64 := by
      generalize b.opcode = op
      rcases op with op | op <;> cases op <;> decide
    refine Finset.sum_eq_zero fun j hj => ?_
    have hj' := Finset.mem_range.mp (Finset.mem_filter.mp hj).1
    rcases hd with h | h
    · simp [h, CharTwo.add_self_eq_zero]
    · rw [h, BitVec.getLsbD_allOnes, BitVec.getLsbD_allOnes]
      simp [hj', bound, CharTwo.add_self_eq_zero]

/-- The source table for a valid block index uses its own class's padded records. -/
private lemma records_eq (i : Fin witness.sparse.blocks.length) :
    (witness.sources data).records i = recordAt witness.layout.counts
      (witness.live data) (witness.sparse.blocks.get i).opcode := by
  funext index
  have count := (block_size witness _ (List.get_mem _ i)).1
  simp only [List.get_eq_getElem] at count
  simp only [SparseSources.records, ArithmeticWitness.sources, List.getElem?_eq_getElem i.isLt,
    List.get_eq_getElem, count, recordAt]

include hot positions in
/-- Reindexing the sign claims by the finite block indices preserves their order. -/
private lemma signs_iff (o : SparseOpenings witness.sparse) :
    (∀ i : Fin witness.sparse.blocks.length,
      ∀ e ∈ signEndpoints witness.sparse o.draws i.val (witness.sparse.blocks.get i),
        endpointHolds view data e) ↔
      ∀ v ∈ witness.sparse.signExtensionClaims (witness.sources data) o.draws, v = 0 := by
  rw [SparseShape.signExtensionClaims, List.forall_mem_flatMap]
  rw [Fin.forall_iff]
  simp only [List.mem_range]
  refine forall_congr' fun j => forall_congr' fun hj => ?_
  let i : Fin witness.sparse.blocks.length := ⟨j, hj⟩
  rw [List.getElem?_eq_getElem hj]
  have hr := records_eq (data := data) witness i
  change (witness.sources data).records j = _ at hr
  simp only [hr, i]
  unfold signEndpoints
  simp only [List.get_eq_getElem]
  cases hs : witness.sparse.blocks[j].opcode.integerClass.signExtension with
  | none => simp
  | some s =>
    simp only [List.forall_mem_singleton]
    exact sign_iff witness hot positions _ (List.getElem_mem _) s hs _ _

/-- Finite comparison outputs contain exactly six unconditional and two optional values. -/
private lemma comparison_entries (p : Fin 8 → Prop) (a b : Prop) :
    ((a → p 0) ∧ p 1 ∧ p 2 ∧ p 5 ∧ p 6 ∧ (b → p 7)) ∧ (p 3 ∧ p 4) ↔
      ∀ i, (i = 0 → a) → (i = 7 → b) → p i := by
  constructor
  · rintro ⟨⟨h0,h1,h2,h5,h6,h7⟩,h3,h4⟩ i ha hb
    fin_cases i <;> first | assumption | exact h0 (ha rfl) | exact h7 (hb rfl)
  · intro h
    exact ⟨⟨fun ha => h 0 (fun _ => ha) (by simp), h 1 (by simp) (by simp),
      h 2 (by simp) (by simp), h 5 (by simp) (by simp), h 6 (by simp) (by simp),
      fun hb => h 7 (by simp) (fun _ => hb)⟩, h 3 (by simp) (by simp), h 4 (by simp) (by simp)⟩

/-- A decoder reports both native position digits, omitting its advice bit. -/
private lemma decoder_entries (p : Fin 3 → Prop) :
    (p 1 ∧ p 2) ↔ ∀ i, i ≠ 0 → p i := by
  constructor
  · rintro ⟨h1,h2⟩ i h
    fin_cases i <;> first | contradiction | assumption
  · exact fun h => ⟨h 1 (by decide), h 2 (by decide)⟩

include hot positions in
/-- Each sparse member's native openings are exactly its projected claims. -/
private lemma members_iff (b : Block) (hb : b ∈ witness.sparse.blocks) (o : BlockOpenings b) :
    let r := recordAt witness.layout.counts (witness.live data) b.opcode
    let hasC := SparseShape.hasComparison b.opcode
    let hasD := SparseShape.hasDecoder b.opcode
    let w := decoderBitVariables b.opcode
    ((∀ e ∈ (if hasC then comparisonEndpoints b o else []), endpointHolds view data e) ∧
      (∀ e ∈ ((if hasC then positionEndpoints b (subPoint o.comparisonPoint 6 6)
          (subPoint o.comparisonPoint 12 b.logCapacity)
          ![o.comparisonValues 3, o.comparisonValues 4] else []) ++
        (if hasD then positionEndpoints b (subPoint o.decoderPoint w 6)
          (subPoint o.decoderPoint (w + 6) b.logCapacity)
          ![o.decoderValues 1, o.decoderValues 2] else [])), endpointHolds view data e)) ↔
      (hasC = true → ∀ i : Fin 8, (i = 0 → b.opcode.shape = .remu) →
        (i = 7 → (comparisonOf b.opcode).target = .signedDivisor) →
        o.comparisonValues i = drawAt
          ((comparisonMember b.opcode b.logCapacity r 0 0 0 0 b.records).endpoints o.comparisonPoint)
          i.val) ∧
      (hasD = true → ∀ i : Fin 3, i ≠ 0 → o.decoderValues i =
        (decoderMember b.opcode b.logCapacity r [] b.records).endpoints o.decoderPoint i) := by
  intro r hasC hasD w
  rw [List.forall_mem_append, ← and_assoc]
  apply and_congr
  · by_cases h : hasC = true
    · rw [ite_eq_left h, ite_eq_left h, imp_iff_right h]
      have hc := comparison_iff witness hot positions b hb o h
      dsimp only at hc
      rw [hc]
      have hp := position_iff witness hot positions b hb (subPoint o.comparisonPoint 6 6)
        (subPoint o.comparisonPoint 12 b.logCapacity) ![o.comparisonValues 3, o.comparisonValues 4]
      dsimp only at hp
      rw [hp]
      let member := comparisonMember b.opcode b.logCapacity r 0 0 0 0 b.records
      refine Iff.trans ?_ (comparison_entries (fun i => o.comparisonValues i =
        drawAt (member.endpoints o.comparisonPoint) i.val) _ _)
      refine and_congr Iff.rfl ?_
      have minimum : 7 ≤ member.endpointCount := by
        change 7 ≤ (comparisonOf b.opcode).target.endpointCount
        cases (comparisonOf b.opcode).target <;> decide
      have low : (3 : Fin 8).val < member.endpointCount := lt_of_lt_of_le (by decide) minimum
      have high : (4 : Fin 8).val < member.endpointCount := lt_of_lt_of_le (by decide) minimum
      simp only [drawAt, dite_eq_left low, dite_eq_left high]
      rfl
    · simp [h]
  · by_cases h : hasD = true
    · rw [ite_eq_left h, imp_iff_right h]
      have hp := position_iff witness hot positions b hb (subPoint o.decoderPoint w 6)
        (subPoint o.decoderPoint (w + 6) b.logCapacity) ![o.decoderValues 1, o.decoderValues 2]
      dsimp only at hp
      rw [hp]
      exact decoder_entries (fun i => o.decoderValues i =
        (decoderMember b.opcode b.logCapacity r [] b.records).endpoints o.decoderPoint i)
    · simp [h]

include hot positions in
/-- The sparse endpoint list preserves exactly the native part of the sparse openings. -/
private lemma sparse_endpoints_iff (o : SparseOpenings witness.sparse) :
    (∀ e ∈ o.endpoints, endpointHolds view data e) ↔ o.NativeHolds (witness.sources data) := by
  simp only [SparseOpenings.endpoints, List.forall_mem_append, List.forall_mem_flatMap,
    List.mem_finRange, true_implies, SparseOpenings.NativeHolds, and_assoc]
  rw [signs_iff witness hot positions o, ← forall_and]
  apply and_congr_right
  intro _
  refine forall_congr' fun i => ?_
  rw [records_eq witness i]
  exact members_iff witness hot positions _ (List.get_mem _ i) (o.block i)

-- CHECK: crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer
-- reuses the read plan only for the same ordered source list.
/-- Index the compiled leaves and sparse openings in the prepared composition. -/
theorem registration_of_composition : EndpointRegistrationExists := by
  intro O view witness stage split reported
  let claims := witness.endpoints stage split reported
  let prepared := view.registration
  constructor
  · rintro ⟨layout, sources⟩
    have locate (i : Fin claims.length) : ∃ j, prepared.source j = (claims.get i).source :=
      List.mem_ofFn.mp ((sources (claims.get i).source).mpr
        (.inr (.inr ⟨_, claims.get_mem i, rfl⟩)))
    choose index source using locate
    have injective : Function.Injective prepared.source :=
      fun _ _ h => prepared.sorted.injective (congrArg SourceId.code h)
    have used (j : Fin view.sourceCount) :
        (∃ i, index i = j) ∨ j = prepared.adviceSource ∨ j = prepared.immSource := by
      have present : prepared.source j ∈ List.ofFn prepared.source := List.mem_ofFn.mpr ⟨j, rfl⟩
      rcases (sources _).mp present with advice | immediate | ⟨e, mem, eq⟩
      · exact .inr (.inl (injective (advice.trans prepared.advice_eq.symm)))
      · exact .inr (.inr (injective (immediate.trans prepared.imm_eq.symm)))
      · obtain ⟨i, rfl⟩ := List.mem_iff_get.mp mem
        exact .inl ⟨i, injective ((source i).trans eq)⟩
    let order : SourceOrder view.sourceCount :=
      ⟨claims.length, claims.get, prepared.source, prepared.sorted, index, source,
        prepared.adviceSource, prepared.advice_eq, prepared.immSource, prepared.imm_eq, used⟩
    exact ⟨order, rfl, layout, List.ofFn_get claims⟩
  · rintro ⟨order, listed, layout, endpoints⟩
    change List.ofFn order.endpoint = witness.endpoints stage split reported at endpoints
    refine ⟨layout, fun source => ?_⟩
    rw [← listed, ← endpoints]
    constructor
    · intro mem
      obtain ⟨j, rfl⟩ := List.mem_ofFn.mp mem
      rcases order.sources_registered j with ⟨i, rfl⟩ | rfl | rfl
      · exact .inr (.inr ⟨_, List.mem_ofFn.mpr ⟨i, rfl⟩, (order.endpoint_eq i).symm⟩)
      · exact .inl order.advice_eq
      · exact .inr (.inl order.imm_eq)
    · rintro (rfl | rfl | ⟨e, mem, rfl⟩)
      · exact List.mem_ofFn.mpr ⟨_, order.advice_eq⟩
      · exact List.mem_ofFn.mpr ⟨_, order.imm_eq⟩
      · obtain ⟨i, rfl⟩ := List.mem_ofFn.mp mem
        exact List.mem_ofFn.mpr ⟨_, order.endpoint_eq i⟩

-- CHECK: crates/binary-jolt-verifier/src/bitz/leaves/compile.rs::original
-- adds each complemented bit's weight to both physical reads.
/-- Both primitive reads receive the coefficient of the complemented column. -/
theorem signed_div_weights (stage : IntegerStage) (split : stage.Split) :
    SignedDivWeights stage split := by
  intro opcode bit slot division
  have reads : (columnReads opcode)[3 * opcode.width + bit.val]? =
      some [(.word .advice, bit.val), (.word .rs1, opcode.width - 1)] := by
    simp only [columnReads, MOpcode.integerClass, division, Shape.integerClass,
      List.flatMap_cons, ViewKind.bitWidth]
    iterate 3
      rw [List.getElem?_append_right (by simp only [List.length_map, List.length_range]; omega),
        List.length_map, List.length_range]
    rw [show 3 * opcode.width + bit.val - opcode.width - opcode.width - opcode.width = bit.val by omega,
      List.getElem?_append_left (by simp), List.getElem?_map,
      List.getElem?_range bit.isLt]
    rfl
  simp [reads]

/-- A routed primitive is native, and the trace reads exactly its word or flag. -/
private lemma router_read (entry : RecordSource) (source : CycleSource)
    (route : entry.router = some source) :
    entry.kind = .native ∧ native source.sourceId ∧
      ∀ (width : ℕ) (record : MRecord) (bit : Fin 64),
        sourceBit record source.sourceId bit = Integer.bitValue (entry.read record width bit) := by
  rcases entry with (_ | _ | _ | _) | (_ | _ | _) | _ | _ <;>
    simp [RecordSource.router] at route <;> subst source <;>
    simp [RecordSource.kind, CycleSource.sourceId, native, sourceBit, RecordSource.read,
      MRecord.word, MRecord.flag, Integer.bitValue, boolField, BitVec.testBit_toNat]
  all_goals (intros; rfl)

include hot positions in
/-- The normalized claims use the physical reads of the configured leaf split. -/
private lemma native_endpoints_iff (stage : IntegerStage) (split : stage.Split)
    (layout : witness.layout = stage.plan.layout) :
    (∀ e ∈ nativeEndpoints stage split, endpointHolds view data e) ↔
      ∀ claim ∈ (stage.claims split).normalized.native,
        claim.Holds (stage.plan.bitsOf (witness.live data)) := by
  simp only [nativeEndpoints, List.forall_mem_filterMap, List.mem_finRange, true_implies,
    IntegerStage.claims, LeafBinding.claims, normalizeEndpoints, splitDecoder,
    List.mem_filter, List.mem_ofFn, and_imp, forall_exists_index, forall_apply_eq_imp_iff,
    LogicalClaim.Holds, decide_eq_true_eq]
  refine forall_congr' fun piece => ?_
  have primitive := primitive_source_value stage (witness.live data) (stage.originalWeight split) piece
  dsimp only at primitive
  rw [stage.catalogue.kind]
  cases route : (stage.catalogue.entry piece).2.router with
  | none =>
    have other : (stage.catalogue.entry piece).2.kind ≠ .native := by
      generalize (stage.catalogue.entry piece).2 = entry at route ⊢
      rcases entry with (_ | _ | _ | _) | (_ | _ | _) | _ | _ <;>
        simp [RecordSource.kind, RecordSource.router] at route ⊢
    simp [other]
  | some source =>
    obtain ⟨kind, allowed, reads⟩ := router_read _ _ route
    simp only [Option.map_some, Option.some.injEq, forall_eq', kind, PieceKind.IsDecoder,
      Bool.not_false, forall_const]
    rw [endpoint_iff witness hot positions _ allowed, layout]
    exact iff_of_eq (congrArg (split.values.1 piece = ·)
      ((Integer.Endpoints.primitiveReadSum stage.plan (stage.originalWeight split)
        (stage.catalogue.entry piece) (witness.live data)
        (fun record bit => sourceBit record source.sourceId bit) (fun r b _ => reads _ r b)).trans
        primitive.symm))

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register
-- gathers the live weights after `sourceSplit_reconstructs` removes the public constant.
/-- The registered endpoints are precisely the normalized and sparse native obligations. -/
theorem endpoint_claims_iff : EndpointClaimsIff := by
  intro O view witness stage split reported data registered hot positions
  obtain ⟨layout, endpoints⟩ := registered
  refine ⟨signed_div_weights stage split,
    sourceSplit_reconstructs stage (witness.live data) (stage.originalWeight split), ?_⟩
  have coverage : ((view.registration.endpointValues, data) ∈ coverageInputLanguage view) ↔
      (∀ e ∈ List.ofFn view.registration.endpoint, endpointHolds view data e) ∧
        MembershipHolds view data := by
    rw [List.forall_mem_ofFn_iff]
    simp only [coverageInputLanguage, Set.mem_ofPred_eq, Registration.endpointValues, virtualClaim,
      Registration.endpointWeight, BridgeView.virtualSource, view.registration.endpoint_eq, endpointHolds]
    rfl
  rw [coverage, endpoints, ArithmeticWitness.endpoints, List.forall_mem_append,
    native_endpoints_iff witness hot positions stage split layout,
    sparse_endpoints_iff witness hot positions reported, and_assoc]

-- CHECK: crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream
-- passes the same original commitment. `committed_vector` transfers the native claims.
/-- The stage's output uses the sheets and partials of the same registered run. -/
theorem endpoint_registration_iff : EndpointRegistrationIff := by
  refine ⟨endpoint_claims_iff, ?_⟩
  intro O view context split reported data earlier registered hot positions selected
  let stage := context.front.stage
  let output := context.data data
  have coverage := (endpoint_claims_iff view (context.witness split) stage split reported
    data registered hot positions).2.2
  have vector := committed_vector context split data hot positions selected
  refine ⟨fun member => ⟨(stage.projection_eq output.1).trans (vector member).symm, vector member⟩, ?_⟩
  constructor
  · rintro ⟨checked, carried, decoder, advice, auxiliary⟩
    obtain ⟨native, sparse, member⟩ := coverage.mp checked
    rw [vector member] at native
    exact ⟨⟨carried, decoder, native, advice, auxiliary⟩, sparse, member⟩
  · rintro ⟨⟨carried, decoder, native, advice, auxiliary⟩, sparse, member⟩
    refine ⟨coverage.mpr ⟨?_, sparse, member⟩, carried, decoder, advice, auxiliary⟩
    rw [vector member]
    exact native

end BinaryJoltQed.Piop.Integer.Bridge.MachineProofs
