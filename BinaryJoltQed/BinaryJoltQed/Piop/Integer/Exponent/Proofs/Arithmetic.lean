import BinaryJoltQed.Piop.Integer.Exponent.Statements
import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Generator
import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Expansion
import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Plan
import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Prices
import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Sparse
import ArkLib.Commitments.Functional.BitZ.ExponentLift

/-!
# Arithmetic behind the exponent argument

## Main results

* `generator_orderOf_eq`: `GeneratorOrderEq`.
* `exponent_parity_determines`: `ExponentParityDetermines`.
* `partialSum_lt_of_admits`: `PartialSumLtOfAdmits`.
* `inputLevelValue_eq`: `InputLevelValueEq`.
* `nextLevelValue_eq`: `NextLevelValueEq`.
* `terminalTarget_eq`: `TerminalTargetEq`.
* `compiledSourceSum_eq`: `CompiledSourceSumEq`.
* `auxiliaryClaimSum_eq`: `AuxiliaryClaimSumEq`.
* `endpointClaim_iff`: `EndpointClaimIff`.
* `pendingSparseClaims_hold`: `PendingSparseClaimsHold`.
* `adviceTensor_eq`: `AdviceTensorEq`.
* `physicalCompiledSourceSum_eq`: `PhysicalCompiledSourceSumEq`.
* `narrowAdvice_ignores_oddCells`: `NarrowAdviceIgnoresOddCells`.
* `adviceClaims_iff`: `AdviceClaimsIff`.
* `adviceQuery_iff`: `AdviceQueryIff`.
* `pendingSparseShape_wellFormed`: `PendingSparseShapeWellFormed`.
* `pendingSparseClaims_iff`: `PendingSparseClaimsIff`.
* `physicalPendingSparseClaims_iff`: `PhysicalPendingSparseClaimsIff`.
* `exponentLedger_eq`: `ExponentLedgerEq`.
-/

namespace BinaryJoltQed.Piop.Integer

/-- The generator has order $2^{128} - 1$. -/
theorem generator_orderOf_eq : GeneratorOrderEq := by
  exact ghash_order

/-- The exponent and parity obligations determine a partial below $2^{128}$. -/
theorem exponent_parity_determines : ExponentParityDetermines := by
  intro a b ha hb he hp
  have hord : orderOf generator = 2 ^ 128 - 1 := generator_orderOf_eq
  have hfin := orderOf_pos_iff.mp (show 0 < orderOf generator by rw [hord]; decide)
  have hmod := hfin.pow_eq_pow_iff_modEq.mp he
  rw [hord] at hmod
  have cop : Nat.Coprime 2 (2 ^ 128 - 1) := by decide
  have bound : 2 ^ 128 ≤ 2 * (2 ^ 128 - 1 : ℕ) := by decide
  exact ((Nat.modEq_and_modEq_iff_modEq_mul cop).mp ⟨hp, hmod⟩).eq_of_lt_of_lt
    (ha.trans_le bound) (hb.trans_le bound)

/-- An admitted modulus keeps every partial below $2^{128}$. -/
theorem partialSum_lt_of_admits : PartialSumLtOfAdmits := by
  intro n s q p l t j hq hadm hl
  let : NeZero q := ⟨hq.ne'⟩
  have hr : s.logRows l ≤ s.maxRowLog :=
    Finset.le_sup (f := s.logRows) (Finset.mem_range.mpr (Nat.lt_succ_of_le hl))
  unfold ExponentSchedule.AdmitsModulus at hadm
  have hm : s.maxRowLog ≤ 128 := by
    by_contra! h
    rw [Nat.sub_eq_zero_of_le h.le, pow_zero] at hadm
    exact (Nat.not_lt_of_le hq) hadm
  calc
    _ ≤ ∑ _ ∈ Finset.range (2 ^ s.logRows l), q := by
      apply Finset.sum_le_sum
      intro i _
      split
      · exact (ZMod.val_lt _).le
      · exact hq.le
    _ = 2 ^ s.logRows l * q := by simp
    _ < 2 ^ s.logRows l * 2 ^ (128 - s.maxRowLog) :=
      Nat.mul_lt_mul_of_pos_left hadm (by positivity)
    _ ≤ 2 ^ 128 := by
      rw [← pow_add]
      exact Nat.pow_le_pow_right (by decide) ((Nat.add_le_add_right hr _).trans_eq (Nat.add_sub_of_le hm))

/-- The input level's value is the bit query's value. -/
theorem inputLevelValue_eq : InputLevelValueEq := by
  intro sys s q p bits
  unfold ExponentSchedule.levelValue multilinearAt
  change (∑ i ∈ Finset.range (2 ^ sys.logBits),
    ExponentSchedule.factorProduct (s.levelFactor p 0) 0 sys.logBits i *
      if boundedBits bits i then 1 else 0) = _
  rw [← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [boundedBits, i.isLt, ↓reduceDIte, IntegerSystem.bitTable]
  congr 1
  unfold cubeWeight ExponentSchedule.factorProduct
  rw [← Fin.prod_univ_eq_prod_range]
  exact Finset.prod_congr rfl fun j _ => by simp [ExponentSchedule.levelFactor, j.isLt]

open ExponentSchedule

/-- A flattened sum can be grouped by its high index. -/
private theorem sum_blocks {R : Type} [AddCommMonoid R] (f : ℕ → R) (m n : ℕ) :
    ∑ i ∈ Finset.range (m * n), f i =
      ∑ j ∈ Finset.range n, ∑ i ∈ Finset.range m, f (i + m * j) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Nat.mul_succ, Finset.sum_range_add, ih, Finset.sum_range_succ]
    simp only [Nat.add_comm (m * n)]

/-- Splitting the factors at the low coordinates gives one row and one column weight. -/
private theorem factor_split {R : Type} [CommRing R] (f : ℕ → R × R) (r c i j : ℕ)
    (hi : i < 2 ^ r) :
    factorProduct f 0 (r + c) (i + 2 ^ r * j) =
      factorProduct f 0 r i * factorProduct f r c j := by
  unfold factorProduct
  rw [Finset.prod_range_add, Nat.add_comm i]
  congr 1
  · refine Finset.prod_congr rfl fun k hk => ?_
    simp [Nat.testBit_two_pow_mul_add _ hi, Finset.mem_range.mp hk]
  · refine Finset.prod_congr rfl fun k _ => ?_
    simp [Nat.testBit_two_pow_mul_add _ hi]

/-- Reindex a tensor evaluation by columns, with the row sum inside. -/
private theorem tensor_columns {R : Type} [CommRing R] (f : ℕ → R × R) (r c : ℕ)
    (t : ℕ → Bool) :
    (∑ i ∈ Finset.range (2 ^ (r + c)), factorProduct f 0 (r + c) i *
        if t i then 1 else 0) =
      ∑ j : Fin (2 ^ c), factorProduct f r c j *
        ∑ i ∈ Finset.range (2 ^ r), if t (i + 2 ^ r * j.val) then factorProduct f 0 r i else 0 := by
  rw [pow_add, sum_blocks, ← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i hi => ?_
  rw [factor_split _ _ _ _ _ (Finset.mem_range.mp hi)]
  split <;> simp [mul_comm]

/-- With canonical residues, the inner row sum is the reduction of the integer partial. -/
private theorem level_columns {n q : ℕ} (s : ExponentSchedule n) (p : Fin n → ZMod q)
    (l : ℕ) (t : ℕ → Bool) (hq : 0 < q) (hl : l ≤ s.nonterminalCount) :
    s.levelValue p l t = ∑ j : Fin (2 ^ s.columnLog l),
      s.columnCoefficient p l j * (s.partialSum p l t j : ZMod q) := by
  let : NeZero q := ⟨hq.ne'⟩
  have hd : s.logBits l = s.logRows l + s.columnLog l :=
    (Nat.add_sub_of_le (s.logRows_le l hl)).symm
  unfold levelValue
  rw [hd, tensor_columns]
  refine Finset.sum_congr rfl fun j _ => ?_
  unfold partialSum columnCoefficient rowCoefficient
  simp only [Nat.cast_sum, apply_ite Nat.cast, ZMod.natCast_zmod_val, Nat.cast_zero]

/-- The binary digits below a cutoff reconstruct the residue modulo that power of two. -/
private theorem sum_digits (v k : ℕ) :
    (∑ i ∈ Finset.range k, if v.testBit i then 2 ^ i else 0) = v % 2 ^ k := by
  induction k with
  | zero => simp [Nat.mod_one]
  | succ k ih =>
    rw [Finset.sum_range_succ, ih, Nat.mod_pow_succ, Nat.testBit_eq_decide_div_mod_eq]
    rcases Nat.mod_two_eq_zero_or_one (v / 2 ^ k) with h | h <;> simp [h]

/-- The seven low factors of a successor level encode the place value of a bit. -/
private theorem partial_factor {n q : ℕ} (s : ExponentSchedule n) (p : Fin n → ZMod q)
    (l i : ℕ) (hi : i < 2 ^ partialRowLog) :
    factorProduct (s.levelFactor p (l + 1)) 0 partialRowLog i = (2 : ZMod q) ^ i := by
  have hd := (sum_digits i partialRowLog).trans (Nat.mod_eq_of_lt hi)
  conv => rhs; rw [← hd, ← Finset.prod_pow_eq_pow_sum]
  refine Finset.prod_congr rfl fun k hk => ?_
  simp [levelFactor, Finset.mem_range.mp hk, pow_ite]

/-- The next level keeps the value of the level below it. -/
theorem nextLevelValue_eq : NextLevelValueEq := by
  intro n s q p l t hq hadm hl
  rw [level_columns s p l t hq hl.le]
  have hd : s.logBits (l + 1) = partialRowLog + s.columnLog l := by
    rw [Nat.add_comm partialRowLog]; rfl
  unfold levelValue
  rw [hd, tensor_columns]
  refine Finset.sum_congr rfl fun j _ => ?_
  congr 1
  · unfold columnCoefficient factorProduct
    refine Finset.prod_congr rfl fun i _ => ?_
    simp [levelFactor, Nat.add_comm i (s.logRows l)]
  · have hfit : s.partialSum p l t j < 2 ^ (2 ^ partialRowLog) :=
      partialSum_lt_of_admits n s q p l t j hq hadm hl.le
    have hdigit := (sum_digits _ _).trans (Nat.mod_eq_of_lt hfit)
    conv => rhs; rw [← hdigit, Nat.cast_sum]
    refine Finset.sum_congr rfl fun i hi => ?_
    have h := Finset.mem_range.mp hi
    rw [Nat.add_mul_div_left _ _ (by positivity), Nat.div_eq_of_lt h, Nat.zero_add,
      Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt h, partial_factor s p l i h]
    split <;> simp

/-- The terminal target of the true partials is the terminal level's value. -/
theorem terminalTarget_eq : TerminalTargetEq := by
  intro n s q p t hq hadm
  rw [level_columns s p s.terminal _ hq le_rfl]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [honestTerminalPartials, wordOfNat,
    Nat.mod_eq_of_lt (partialSum_lt_of_admits n s q p s.terminal _ j hq hadm le_rfl)]

/-- The source values sum to the logical claim adjusted for the dummy records. -/
theorem compiledSourceSum_eq : CompiledSourceSumEq := by
  exact split_total

/-- The zero-extended weight gives the same sum on the entire auxiliary payload. -/
theorem auxiliaryClaimSum_eq : AuxiliaryClaimSumEq := by
  intro n s l claim payload
  let a := s.auxiliaryOffset l
  let term := fun (i : Fin (2 ^ s.logBits (l.val + 1))) (j : Fin (2 ^ s.payloadLog)) =>
    if a + i.val = j.val then claim.weight i * bitValue (payload j) else 0
  trans ∑ i, ∑ j, term i j
  · refine Finset.sum_congr rfl fun i _ => ?_
    change claim.weight i * bitValue (boundedBits payload (a + i.val)) = _
    by_cases h : a + i.val < 2 ^ s.payloadLog
    · rw [Finset.sum_eq_single (⟨a + i.val, h⟩ : Fin (2 ^ s.payloadLog))]
      · simp [boundedBits, h, term]
      · intro j _ hj
        exact ite_eq_right fun he => hj (Fin.ext he.symm)
      · simp
    · have hz (j : Fin (2 ^ s.payloadLog)) : a + i.val ≠ j.val :=
        ne_of_gt (lt_of_lt_of_le j.isLt (Nat.le_of_not_lt h))
      simp [boundedBits, h, bitValue, term, hz]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  change _ = (if a ≤ j.val then pointAt claim.weight (j.val - a) else 0) * _
  by_cases h : a ≤ j.val ∧ j.val - a < 2 ^ s.logBits (l.val + 1)
  · rw [Finset.sum_eq_single (⟨j.val - a, h.2⟩ : Fin (2 ^ s.logBits (l.val + 1)))]
    · simp [term, h.1, pointAt, h.2, Nat.add_sub_of_le h.1]
    · intro i _ hi
      exact ite_eq_right fun he => hi (Fin.ext (by simp [← he]))
    · simp
  · have hz (i : Fin (2 ^ s.logBits (l.val + 1))) : a + i.val ≠ j.val := by
      intro he
      exact h (by simp [← he, i.isLt])
    simp only [term, hz, ↓reduceIte, Finset.sum_const_zero]
    split
    · rename_i hle
      simp [pointAt, show ¬ j.val - a < 2 ^ s.logBits (l.val + 1) from fun hi => h ⟨hle, hi⟩]
    · simp

/-- The local and global claims agree when the tiles place every active source bit once. -/
theorem endpointClaim_iff : EndpointClaimIff := by
  intro s c d log tiles table ht h
  unfold OriginalClaim.Holds
  rw [endpoint_on_support c d table ht]
  intro t hm he r b hl hu _
  exact (h t hm he r b hl hu).trans (by rw [he])

/-- The decoder and auxiliary claims supply the sparse prologue alongside its other checks. -/
theorem pendingSparseClaims_hold : PendingSparseClaimsHold := by
  intro s sch c d payload
  dsimp only
  intro hc hb
  have hr := route_pieces c d payload auxiliaryClaimSum_eq (fun p => p.Holds d)
  simp only [ite_self] at hr
  exact ⟨sparse_well_formed c, (hr.mp ⟨hc, hb⟩).1⟩

/-- The tensor reads give the effective endpoint on arbitrary configured cells. -/
theorem adviceTensor_eq : AdviceTensorEq := by
  intro s a c d _
  exact tensor_endpoint a d c

/-- The split equation holds on arbitrary committed data. A narrow interleaved read is the
Boolean value of the even cell of its logical bit pair, and the unused odd cells contribute zero.
Other layouts read every in-range cell.
`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims` -/
theorem physicalCompiledSourceSum_eq : PhysicalCompiledSourceSumEq := by
  intro s sch a c d
  simp_rw [physical_piece]
  exact physical_total s d a c.weight

/-- A narrow interleaved claim reads only the even cells of its live ranks. Tables that agree
there give the same claim, since every other rank has zero weight. -/
theorem narrowAdvice_ignores_oddCells : NarrowAdviceIgnoresOddCells := by
  intro s a c d other _ narrow agree
  simp only [AdvicePlacement.readsEvenCells, Bool.and_eq_true, beq_iff_eq] at narrow
  rw [tensor_endpoint a d c, tensor_endpoint a other c]
  unfold AdvicePlacement.endpointValue Bridge.virtualClaim
  refine Finset.sum_congr rfl fun rank _ => Finset.sum_congr rfl fun bit _ => ?_
  by_cases zero : c.endpointWeight a.logRecords a.tiles rank bit = 0
  · rw [zero, zero_mul, zero_mul]
  · congr 1
    obtain ⟨t, ht, hne⟩ : ∃ t ∈ a.tiles,
        (if t.opcode = c.piece.opcode ∧ t.offset ≤ rank.val ∧
          rank.val < t.offset + 2 ^ t.logSize then
          c.weight (t.localStart + (rank.val - t.offset)) bit else 0) ≠ 0 := by
      by_contra! none
      refine zero (List.sum_eq_zero fun x hx => ?_)
      obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hx
      exact none t ht
    obtain ⟨he, hl, hu⟩ : t.opcode = c.piece.opcode ∧ t.offset ≤ rank.val ∧
        rank.val < t.offset + 2 ^ t.logSize := by
      by_contra outside
      exact hne (ite_eq_right_iff.mpr fun inside => absurd inside outside)
    simp only [AdvicePlacement.read]
    split
    · rename_i low
      have same := agree t ht he (rank.val - t.offset) (by omega) bit low
      rw [Nat.add_sub_of_le hl] at same
      rw [narrow.2] at low
      simp only [AdvicePlacement.bitCell, narrow.1, ↓reduceIte, Nat.mod_eq_of_lt low,
        Nat.div_eq_of_lt low, add_zero, AdvicePlacement.cellValue]
      exact congrArg bitValue same
    · rfl

/-- On correctly projected records the two claim relations agree. -/
theorem adviceClaims_iff : AdviceClaimsIff := by
  intro s sch a c d payload hp
  unfold AdvicePlacement.ClaimsHold
  have hpiece (k) : a.sourceValue (c.boundPiece k) d = s.honestSplit d c.weight k :=
    (physical_piece s d a c k).trans (projected_piece s d a hp k c.weight)
  simp_rw [hpiece]
  rfl

open BF128Ghash (ConcreteBF128Ghash)

/-- Casting a natural into the binary field retains exactly its parity. -/
private theorem parity_cast (n : ℕ) :
    bitValue (n % 2 = 1) = (n : ConcreteBF128Ghash) := by
  rcases Nat.mod_two_eq_zero_or_one n with h | h <;>
    simp [bitValue, BF128Ghash.natCast, h]

/-- Each Boolean row factor contributes its coefficient to the exponent exactly when set. -/
private theorem row_factor (a : ℕ) (x : Bool) :
    1 + (generator ^ a + 1) * bitValue x = generator ^ (if x then a else 0) := by
  have h := BitZ.bitFactor_eq_pow generator a x.toNat (by cases x <;> decide)
  rw [sub_eq_add_neg, show -(1 : ConcreteBF128Ghash) = 1 by rfl, add_comm] at h
  cases x <;> simpa only [bitValue, Bool.toNat, Bool.cond_true, Bool.cond_false,
    Bool.false_eq_true, ↓reduceIte, Nat.cast_zero, Nat.cast_one, Nat.mul_zero, Nat.mul_one] using h

/-- A column's product and parity are the two encodings of its integer partial. -/
private theorem column_checks {n q : ℕ} (s : ExponentSchedule n) (p : Fin n → ZMod q)
    (t : ℕ → Bool) (j : ℕ) (v : ℕ) (hv : v < 2 ^ 128) (ht : s.partialSum p 0 t j < 2 ^ 128) :
    let entry := fun i => bitValue (t (i + 2 ^ s.logRows 0 * j))
    (generator ^ v = ∏ i ∈ Finset.range (2 ^ s.logRows 0),
        (1 + (s.rowBase p 0 i + 1) * entry i) ∧
      bitValue (v % 2 = 1) =
        ∑ i ∈ Finset.range (2 ^ s.logRows 0), s.rowParity p 0 i * entry i) ↔
      v = s.partialSum p 0 t j := by
  have hpar : (s.partialSum p 0 t j : ConcreteBF128Ghash) =
      ∑ i ∈ Finset.range (2 ^ s.logRows 0),
        s.rowParity p 0 i * bitValue (t (i + 2 ^ s.logRows 0 * j)) := by
    unfold partialSum rowParity
    rw [Nat.cast_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [parity_cast]
    split <;> simp [*, bitValue]
  dsimp only
  simp only [rowBase, row_factor, Finset.prod_pow_eq_pow_sum, ← hpar, ← parity_cast]
  constructor
  · rintro ⟨he, hp⟩
    apply exponent_parity_determines v _ hv ht he
    change bitValue (v % 2 = 1) = bitValue (s.partialSum p 0 t j % 2 = 1) at hp
    rcases Nat.mod_two_eq_zero_or_one v with h | h <;>
      rcases Nat.mod_two_eq_zero_or_one (s.partialSum p 0 t j) with k | k <;>
      simp [bitValue, h, k] at hp ⊢
  · rintro rfl
    exact ⟨rfl, rfl⟩

/-- For projected words the product and parity recover the bit query. -/
theorem adviceQuery_iff : AdviceQueryIff := by
  intro s sch a q d hp hq hadm
  let t := boundedBits (s.bitsOf d)
  have he (j : Fin (2 ^ sch.columnLog 0)) (i : ℕ) (hi : i < 2 ^ sch.logRows 0) :
      a.logicalEntry d (i + 2 ^ sch.logRows 0 * j.val) =
        bitValue (t (i + 2 ^ sch.logRows 0 * j.val)) := by
    have hd : sch.logRows 0 + sch.columnLog 0 = s.system.logBits :=
      Nat.add_sub_of_le (sch.logRows_le 0 (Nat.zero_le _))
    have hb : i + 2 ^ sch.logRows 0 * j.val < 2 ^ s.system.logBits := by
      have h := Nat.mul_le_mul_left (2 ^ sch.logRows 0) j.isLt
      rw [Nat.mul_succ, ← pow_add, hd] at h
      exact (Nat.add_lt_add_right hi _).trans_le (by rwa [Nat.add_comm])
    simpa only [t, boundedBits, hb, ↓reduceDIte] using! projected_entry s d a hp ⟨_, hb⟩
  have hfit (j : ℕ) := partialSum_lt_of_admits _ sch _ q.point 0 t j hq hadm (Nat.zero_le _)
  have hval := inputLevelValue_eq s.system sch _ q.point (s.bitsOf d)
  rw [level_columns sch q.point 0 _ hq (Nat.zero_le _)] at hval
  unfold AdvicePlacement.queryLanguage bitQueryLanguage
  simp only [Set.mem_ofPred_eq]
  rw [← hval]
  constructor
  · rintro ⟨v, hv, checks⟩
    rw [hv]
    refine Finset.sum_congr rfl fun j _ => ?_
    have hc := checks j
    have heq : (v j).val = sch.partialSum q.point 0 t j := by
      apply (column_checks sch q.point t j _ (v j).isLt (hfit j)).mp
      exact ⟨hc.1.trans (Finset.prod_congr rfl fun i hi => by rw [he j i (Finset.mem_range.mp hi)]),
        hc.2.trans (Finset.sum_congr rfl fun i hi => by rw [he j i (Finset.mem_range.mp hi)])⟩
    rw [heq]
  · intro hv
    let v := fun j : Fin (2 ^ sch.columnLog 0) => wordOfNat (sch.partialSum q.point 0 t j)
    have hvj (j) : (v j).val = sch.partialSum q.point 0 t j := Nat.mod_eq_of_lt (hfit j)
    refine ⟨v, ?_, ?_⟩
    · simpa only [hvj] using hv
    · intro j
      have hc := (column_checks sch q.point t j _ (v j).isLt (hfit j)).mpr (hvj j)
      exact ⟨hc.1.trans (Finset.prod_congr rfl fun i hi => by rw [he j i (Finset.mem_range.mp hi)]),
        hc.2.trans (Finset.sum_congr rfl fun i hi => by rw [he j i (Finset.mem_range.mp hi)])⟩

/-- Every pending vector gives a well-formed sparse shape. -/
theorem pendingSparseShape_wellFormed : PendingSparseShapeWellFormed := by
  intro s sch c
  exact sparse_well_formed c

/-- The sparse input and retained claims recover all pending obligations and sparse checks. -/
theorem pendingSparseClaims_iff : PendingSparseClaimsIff := by
  intro s sch c d payload
  have hr := route_pieces c d payload auxiliaryClaimSum_eq (fun p => p.Holds d)
  simp only [ite_self] at hr
  exact hr

/-- The same routing equivalence holds with physical advice tensors. -/
theorem physicalPendingSparseClaims_iff : PhysicalPendingSparseClaimsIff := by
  intro s sch a c d payload
  have hr := route_pieces c d payload auxiliaryClaimSum_eq
    (fun p => p.value = a.tensorValue p d)
  simp only [AdvicePlacement.ClaimsHold, AdvicePlacement.sourceValue, apply_ite (Eq _)]
  exact hr

/-- The schedule from the plan gives exactly the ordered prices of the ledger. -/
theorem exponentLedger_eq : ExponentLedgerEq := by
  intro plan admitted
  obtain ⟨schedule, parsed, recovered, levels, rank⟩ := schedule_of_admitted plan admitted
  obtain ⟨columns, slots, rows⟩ := schedule_geometry plan schedule levels rank
  exact ⟨schedule, parsed, recovered, levels, rank, columns, slots, rows,
    fun sources => prices_ledger plan schedule sources parsed⟩

end BinaryJoltQed.Piop.Integer
