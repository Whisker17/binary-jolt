import BinaryJoltQed.Exec.FetchedOpenings
import BinaryJoltQed.Piop.Memory.Bytecode.Statements
import BinaryJoltQed.Protocol.Constraints.Lemmas
import BinaryJoltQed.Verifier.Image

/-!
# Proofs about the summand and the languages of the bytecode read-address batch

## Main statements

* `terminal_claim_iff`: proof of `TerminalClaimIff`.
* `addressClaimAt_eq_opening`: proof of `AddressClaimAtEqOpening`.
* `inputLanguage_iff_identity`: proof of `InputLanguageIffIdentity`.
* `finalLaneSum_of_haltCheck`: proof of `FinalLaneSumOfHaltCheck`.
* `memoryBytecodeEntries_of_residuals`: proof of `MemoryBytecodeEntriesOfResiduals`.
-/

namespace BinaryJoltQed.Piop.Memory.Bytecode

open CPoly
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages.Memory.Bytecode (Claims coeff haltCheck haltCheck_sound)
open EvalContext (mleAt)
open Protocol.Tables (BytecodeGroup)
open Router.Cycles (tableAt)

attribute [local instance] fieldComparison lawfulFieldComparison

/-- Interpolation at a Boolean vertex returns the corresponding table cell. -/
private theorem mle_bits {n : ℕ} (k : Fin (2 ^ n)) (f : Fin (2 ^ n) → F128) :
    mleAt (bits k) f = f k := by
  simp [mleAt, eq_bits]

/-- A fully restricted Spartan table evaluates at the challenges in draw order. -/
private theorem eval_fixed {admitted : Admitted} (point : AddressCoordinates admitted 0)
    (table : Fin (2 ^ admitted.logKBytecode) → F128) :
    (Spartan.restrictTable table point.val 0 point.property).eval Fin.elim0 =
      mleAt (addressPoint point) table := by
  have hPoint : (Spartan.columnPoint point.val (Fin.elim0 : Fin 0 → F128) :
      Fin admitted.logKBytecode → F128) = addressPoint point := by
    funext i
    have hi : i.val < point.val.length := by
      rw [show point.val.length = admitted.logKBytecode from point.property]
      exact i.isLt
    simp [Spartan.columnPoint, addressPoint, List.getD, hi]
  rw [Spartan.eval_restrictTable_zero, hPoint,
    CompPoly.CMlPolynomialEval.eval_ofFn_eq_MvPolynomial_MLE', MvPolynomial.MLE',
    MvPolynomial.MLE_eval, mleAt, ← Equiv.sum_comp finFunctionFinEquiv
      (fun k => Protocol.eq (addressPoint point) (bits k) * table k)]
  refine Finset.sum_congr rfl fun vertex _ => ?_
  have hBits : (bits (finFunctionFinEquiv vertex) : Fin admitted.logKBytecode → F128) =
      fun i => ((vertex i : ℕ) : F128) := funext (Exec.bits_finFunctionFinEquiv vertex)
  rw [hBits, ← eq_eq_eqTilde]
  exact congrArg (· * table (finFunctionFinEquiv vertex))
    (Finset.prod_congr rfl fun _ _ => by ring)

/-- A constant multiplier commutes with multilinear extension. -/
private theorem mle_scale {n : ℕ} (x : Fin n → F128) (c : F128) (f : Fin (2 ^ n) → F128) :
    mleAt x (fun k => c * f k) = c * mleAt x f := by
  rw [mleAt, mleAt, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _

/-- Extending a sum of tables amounts to extending each table separately. -/
private theorem mle_sum {n : ℕ} {ι : Type} [Fintype ι] (x : Fin n → F128)
    (f : ι → Fin (2 ^ n) → F128) :
    mleAt x (fun k => ∑ i, f i k) = ∑ i, mleAt x (f i) := by
  simp only [mleAt, Finset.mul_sum]
  exact Finset.sum_comm

/-- Each public fold is already an extension in the address variables. -/
private theorem mle_fold (admitted : Admitted) (points : Points admitted)
    (γ : Fin 17 → F128) (x : Fin admitted.logKBytecode → F128) (e : BytecodeGroup) :
    mleAt x (foldTable admitted points γ e) =
      (bytecodeContext admitted points γ x).bytecodeFolds e := by
  unfold foldTable EvalContext.bytecodeFolds
  apply congrArg (mleAt x)
  funext k
  exact mle_bits k _

/-- With every address coordinate fixed, the claim about the summand holds exactly when the
claimed sum is the terminal value at the true address claim. -/
theorem terminal_claim_iff : TerminalClaimIff := by
  intro admitted points γ β claimedSum point witness
  let x := addressPoint point
  have hFinal : mleAt x (fun k => eqFinalAt admitted (bits k)) = eqFinalAt admitted x := by
    unfold eqFinalAt eqFinalOf
    cases admitted.pub.finalRow <;> simp [mleAt, eq_bits]
  have hLanes : mleAt x (laneSumTable admitted) =
      ∑ y : Fin Batches.variantLanes, columnAt admitted x (Fin.castLE (by decide) y) :=
    mle_sum x (fun y => columnTable admitted (Fin.castLE (by decide) y))
  have hClaim : addressClaimAt admitted points γ x witness =
      ∑ e, (bytecodeContext admitted points γ x).bytecodeFolds e *
        mleAt x (readTable admitted points witness e) := by
    simp only [← mle_scale]
    exact mle_sum x (fun e k => (bytecodeContext admitted points γ x).bytecodeFolds e *
      readTable admitted points witness e k)
  refine ((addressSummand admitted points γ β).mem_language_zero ![0, 1]
    claimedSum point witness).trans ?_
  change (productPolynomial admitted (summandFactors admitted points γ β witness) point).eval
    Fin.elim0 = claimedSum ↔ _
  rw [productPolynomial, CMvPolynomial.eval_sum, Fintype.sum_option]
  simp only [CMvPolynomial.eval_mul, eval_fixed point, summandFactors, terminalValue, terminalValueOf]
  dsimp [x] at hLanes hFinal hClaim
  rw [hClaim, hLanes, mle_scale, hFinal, add_comm, mul_add]
  rw [Finset.mul_sum (a := β)]
  simp only [mle_scale, mle_fold, mul_assoc]

/-- The true address claim is the catalogue's opening of `bytecodeAddressClaim`. -/
theorem addressClaimAt_eq_opening : AddressClaimAtEqOpening := by
  intro admitted points γ x witness
  unfold openingValue
  simp only [PolynomialId.table, VirtualPolynomial.table]
  symm
  refine (dite_eq_left rfl).trans ?_
  exact Exec.BooleanTable.extension_ofOne admitted.logKBytecode
    (Tables.bytecodeAddressClaim admitted.widths (fieldTable witness)
      (bytecodeContext admitted points γ x).bytecodeFolds
      (Tables.bytecodeCycleWeight points.r₃ points.r₄ points.r₅)) x

/-- Under the halt check, the 45 variant columns sum to one at the final row. -/
theorem finalLaneSum_of_haltCheck : FinalLaneSumOfHaltCheck := by
  intro admitted hHalt
  obtain ⟨_, f, hf, hValid, _⟩ := haltCheck_sound hHalt
  refine ⟨f, hf, ?_⟩
  have hSheet := sheetReading_valid (R := F128) _ _ admitted.encoded f
  rw [hValid] at hSheet
  refine Eq.trans ?_ hSheet
  unfold laneSumTable SheetReading.valid SheetReading.Configured.valid
  rw [variantCount_rv64i]
  apply Finset.sum_congr rfl
  intro y _
  exact (sheetRow_lane _ _ f y.val (Fin.castLE (by decide : Batches.variantLanes ≤ 256) y).isLt).symm

/-- The halt check and an entry residual that vanishes at every Boolean point give the machine
equations of batch `memory.bytecode`. -/
theorem memoryBytecodeEntries_of_residuals : MemoryBytecodeEntriesOfResiduals := by
  intro admitted witness hHalt hEntry
  refine ⟨fun i => ?_, haltCheck_sound hHalt⟩
  simpa [entryResidualAt, eq_bits, sub_eq_zero] using hEntry i

/-! ## The catalogue openings -/

/-- Every claimed opening occurs in the input expression of the bytecode member. -/
private theorem claimed_mem_base (ctx : EvalContext F128) (v : Claims)
    (claim : OpeningId × F128) (h : claim ∈ claimedOpenings v) :
    claim.1 ∈ Exec.baseOpenings ctx.logT ctx.widths := by
  simp only [Exec.baseOpenings, List.mem_eraseDups, List.mem_append]
  left
  refine List.mem_flatMap.mpr ⟨Batches.memoryBytecode ctx.widths, by simp [batches], ?_⟩
  simp only [Batches.memoryBytecode, Batches.place, List.map_cons, List.map_nil,
    List.flatMap_cons, List.flatMap_nil, List.append_nil, List.mem_append]
  left
  right
  exact List.mem_map_of_mem (f := Prod.fst) h

/-- A two-part opening first interpolates the selector and then the cycle variable. -/
private theorem spec_two {m n : ℕ} (f : Fin (2 ^ m) → Fin (2 ^ n) → F128)
    (x : Fin m → F128) (r : Fin n → F128) :
    Exec.specOpening (some (BooleanTable.ofTwo m n f)) (Exec.twoPart x r) =
      some (mleAt r fun j => mleAt x fun i => f i j) := by
  erw [Exec.twoPart, Exec.ofFn_append_ofFn,
    Exec.specOpening_ofFn (BooleanTable.ofTwo m n f) (Fin.append x r),
    Exec.BooleanTable.extension_ofTwo]
  congr 1
  simp only [mleAt, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _

/-- A one-part opening directly extends the cycle table. -/
private theorem spec_one {n : ℕ} (f : Fin (2 ^ n) → F128) (r : Fin n → F128) :
    Exec.specOpening (some (BooleanTable.ofOne n f)) (Array.ofFn r) = some (mleAt r f) := by
  erw [Exec.specOpening_ofFn (BooleanTable.ofOne n f) r, Exec.BooleanTable.extension_ofOne]

/-- Equality of claims read in the order of the input expression, with NextPC last. -/
private theorem claims_eq (v w : Claims) :
    v = w ↔ w.imm = v.imm ∧ w.fallThroughPC = v.fallThroughPC ∧ w.pcPlusImm = v.pcPlusImm ∧
      w.pc = v.pc ∧ w.variant = v.variant ∧ w.shiftKind = v.shiftKind ∧
      w.accessKind = v.accessKind ∧ w.keyKind = v.keyKind ∧ w.branch = v.branch ∧
      w.rs1Ra = v.rs1Ra ∧ w.rs2Ra = v.rs2Ra ∧ w.rdWaRead = v.rdWaRead ∧
      w.rdWaWrite = v.rdWaWrite ∧ w.store = v.store ∧ w.nextPC = v.nextPC := by
  rw [eq_comm]
  cases v
  cases w
  simp only [Claims.mk.injEq]
  apply iff_of_eq
  ac_rfl

/-- The fifteen catalogue lookups, expressed as the base configuration's fetched values. -/
private theorem claims_iff (admitted : Admitted) (record : InputStatement admitted)
    (witness : BitTable admitted) :
    ClaimsHold admitted record witness ↔
      record.claims = configuredOpeningsAt admitted (.base admitted) record.points witness := by
  let ctx := bytecodeContext admitted record.points (fun _ => 0) (fun _ => 0)
  have hPoint (claim : OpeningId × F128) (h : claim ∈ claimedOpenings record.claims) :
      Exec.openingPoint ctx claim.1 = Exec.pointOf ctx claim.1 := by
    simp [Exec.openingPoint, claimed_mem_base ctx record.claims claim h]
  let holds (claim : OpeningId × F128) :=
    ∃ point, Exec.pointOf ctx claim.1 = some point ∧
      Exec.specOpening (PolynomialId.table ctx (fieldTable witness) claim.1.polynomial) point =
        some claim.2
  have hLookup : ClaimsHold admitted record witness ↔
      ∀ claim ∈ claimedOpenings record.claims, holds claim := by
    unfold ClaimsHold
    dsimp only
    refine forall_congr' fun claim => forall_congr' fun h => ?_
    rw [hPoint claim h]
  rw [hLookup, claims_eq]
  simp only [claimedOpenings, List.forall_mem_cons, List.not_mem_nil, false_implies,
    implies_true, and_true]
  repeat' apply and_congr
  all_goals
    dsimp only [holds, Exec.pointOf, Exec.routerCyclePoint, PolynomialId.table,
      VirtualPolynomial.table]
    try erw [ite_eq_left (by rfl)]
    simp only [Option.some.injEq, exists_eq_left']
    first | erw [spec_two] | erw [spec_one]
    exact iff_of_eq (Option.some.injEq _ _)

/-! ## The weighted PC terms -/

/-- The successor weight shifts a cycle table one place, with zero at the last cycle. -/
private theorem next_sum {n : ℕ} (r : Fin n → F128) (f : Fin (2 ^ n) → F128) :
    ∑ l, Protocol.next r (bits l) * f l =
      mleAt r (fun j => ∑ l, (if l.val = j.val + 1 then 1 else 0) * f l) := by
  simp only [mleAt, Finset.mul_sum, ← mul_assoc]
  rw [Finset.sum_comm (f := fun j l => Protocol.eq r (bits j) *
    (if l.val = j.val + 1 then 1 else 0) * f l)]
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [← Finset.sum_mul]
  erw [Exec.next_testBit n l.val l.isLt]
  by_cases h : l.val = 0
  · simp [h]
  let prev : Fin (2 ^ n) := ⟨l.val - 1, by omega⟩
  have hPrev (j : Fin (2 ^ n)) : l.val = j.val + 1 ↔ j = prev := by
    simp only [Fin.ext_iff, prev]
    omega
  simp only [hPrev, h, ↓reduceIte, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq',
    Finset.mem_univ]
  rfl

/-- The equality weight at the last cycle is the product of the challenge coordinates. -/
private theorem last_weight {n : ℕ} (r : Fin n → F128) (a : F128) :
    mleAt r (fun j => if j.val + 1 = 2 ^ n then a else 0) = (∏ i, r i) * a := by
  let last : Fin (2 ^ n) := ⟨2 ^ n - 1, by have := Nat.two_pow_pos n; omega⟩
  have hLast (j : Fin (2 ^ n)) : j.val + 1 = 2 ^ n ↔ j = last := by
    simp only [Fin.ext_iff, last]
    omega
  have hWeight : Protocol.eq r (bits last) = ∏ i, r i := by
    refine Finset.prod_congr rfl fun i _ => ?_
    simp only [bits, last, Nat.testBit_two_pow_sub_one, i.isLt, decide_true, ↓reduceIte]
    rw [add_right_comm, CharTwo.add_self_eq_zero, zero_add]
  simp [mleAt, hLast, hWeight]

variable {admitted : Admitted}

/-- Interpolating the PC successor equation contributes the header PC at the last cycle. -/
private theorem next_pc (witness : BitTable admitted) (r : Fin admitted.logT → F128)
    (p : Fin 6 → F128) :
    (∑ j, Protocol.next r (bits j) *
      mleAt p (fun i => Tables.pc admitted.widths (fieldTable witness) admitted.pub i j)) =
    tableAt admitted (Tables.nextPC admitted.widths (fieldTable witness) admitted.pub) p r +
      (∏ i, r i) * lift admitted.pub.final p := by
  let pc := Tables.pc admitted.widths (fieldTable witness) admitted.pub
  let nextPC := Tables.nextPC admitted.widths (fieldTable witness) admitted.pub
  have hStep (j : Fin (2 ^ admitted.logT)) :
      (∑ l : Fin (2 ^ admitted.logT), (if l.val = j.val + 1 then (1 : F128) else 0) *
        mleAt p (fun i => pc i l)) =
      mleAt p (fun i => nextPC i j) +
        if j.val + 1 = 2 ^ admitted.logT then lift admitted.pub.final p else 0 := by
    simp only [← mle_scale, ← mle_sum]
    have hSucc := pcSuccessor_holds admitted.widths (fieldTable witness) admitted.pub
    unfold PcSuccessor at hSucc
    unfold pc
    simp only [hSucc]
    split <;> simp [mleAt, mul_add, Finset.sum_add_distrib, lift, Tables.wordBit,
      Tables.ofBool, nextPC]
  unfold pc at hStep
  rw [next_sum]
  simp only [hStep, ← last_weight]
  simp only [tableAt, Router.Cycles.cycleFactor, mleAt, mul_add, Finset.sum_add_distrib, nextPC]

/-! ## From the row sum to the individual claims -/

/-- Pair a public row function with one of the five weighted bytecode tables. -/
private noncomputable def rowSum (points : Points admitted) (witness : BitTable admitted)
    (e : BytecodeGroup) (f : Fin (2 ^ admitted.logKBytecode) → F128) : F128 :=
  ∑ k, f k * readTable admitted points witness e k

section RowSum

variable (points : Points admitted) (witness : BitTable admitted) (e : BytecodeGroup)

/-- The row pairing distributes over the public fields of a fold. -/
private theorem rowSum_add (f g : Fin (2 ^ admitted.logKBytecode) → F128) :
    rowSum points witness e (fun k => f k + g k) =
      rowSum points witness e f + rowSum points witness e g := by
  simp only [rowSum, add_mul, Finset.sum_add_distrib]

/-- A public coefficient can be taken outside the row pairing. -/
private theorem rowSum_scale (c : F128) (f : Fin (2 ^ admitted.logKBytecode) → F128) :
    rowSum points witness e (fun k => c * f k) = c * rowSum points witness e f := by
  simp only [rowSum, mul_assoc, Finset.mul_sum]

/-- Exchanging rows and cycles turns the row pairing into a weighted fetch. -/
private theorem rowSum_fetch (f : Fin (2 ^ admitted.logKBytecode) → F128) :
    rowSum points witness e f = ∑ j,
      Tables.bytecodeCycleWeight points.r₃ points.r₄ points.r₅ e j *
        Tables.fetch admitted.widths (fieldTable witness) f j := by
  simp only [rowSum, readTable, Tables.bytecodeWeighted, Tables.fetch, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ac_rfl

/-- Interpolating a public selector commutes with fetching it at each cycle. -/
private theorem rowSum_mle {n : ℕ} (x : Fin n → F128)
    (f : Fin (2 ^ admitted.logKBytecode) → Fin (2 ^ n) → F128) :
    rowSum points witness e (fun k => mleAt x (f k)) = ∑ j,
      Tables.bytecodeCycleWeight points.r₃ points.r₄ points.r₅ e j *
        mleAt x (fun i => Tables.fetch admitted.widths (fieldTable witness) (fun k => f k i) j) := by
  rw [rowSum_fetch]
  refine Finset.sum_congr rfl fun j _ => congrArg (_ * ·) ?_
  simp only [Tables.fetch, ← mle_scale, ← mle_sum]

/-- The entry group reads cycle zero, leaving precisely the sampled entry residual. -/
private theorem rowSum_entry (p : Fin 6 → F128) :
    rowSum points witness .entry (fun k => lift (admitted.pub.pc k) p) =
      lift admitted.pub.entry p + entryResidualAt admitted witness p := by
  let zero : Fin (2 ^ admitted.logT) := ⟨0, Nat.two_pow_pos _⟩
  have hZero : (fun _ : Fin admitted.logT => (0 : F128)) = bits zero := by
    funext i
    simp [bits, zero]
  simp only [← mleAt_wordBit, rowSum_mle, Tables.bytecodeCycleWeight, hZero, eq_bits,
    ite_mul, one_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
  simp only [entryResidualAt, Tables.pc, mleAt, mul_sub, Finset.sum_sub_distrib, zero,
    add_sub_cancel]

/-- The next group fetches the shifted PC, including the last-cycle correction. -/
private theorem rowSum_next (p : Fin 6 → F128) :
    rowSum points witness .next (fun k => lift (admitted.pub.pc k) p) =
      tableAt admitted (Tables.nextPC admitted.widths (fieldTable witness) admitted.pub)
        p points.r₃ + (∏ i, points.r₃ i) * lift admitted.pub.final p := by
  rw [← next_pc]
  exact rowSum_mle points witness .next p (fun k i => Tables.wordBit (admitted.pub.pc k) i)

end RowSum

/-- Enumerate the cycle-weight groups in the order of the public folds. -/
private theorem group_sum (f : BytecodeGroup → F128) :
    ∑ e, f e = f .router + f .read + f .value + f .entry + f .next := by
  change ∑ e ∈ ({.router, .read, .value, .entry, .next} : Finset BytecodeGroup), f e = _
  simp [add_assoc]

/-- On a halting program the membership term of the row sum is exactly κ. -/
private theorem sum_factors (points : Points admitted) (witness : BitTable admitted)
    (γ : Fin 17 → F128) (hHalt : haltCheck admitted = true) :
    (∑ k, ∑ term, (summandFactors admitted points γ 1 witness term).1 k *
      (summandFactors admitted points γ 1 witness term).2 k) =
    (∑ e, rowSum points witness e (foldTable admitted points γ e)) +
      bytecodeCoefficient γ .kappa := by
  obtain ⟨f, hf, hLane⟩ := finalLaneSum_of_haltCheck admitted hHalt
  rw [Finset.sum_comm, Fintype.sum_option, add_comm]
  simp [summandFactors, one_mul, eqFinalAt, eqFinalOf, hf, eq_bits, hLane, rowSum]

/-- The five groups evaluate to the true input claim plus the weighted entry residual. -/
private theorem sum_folds (points : Points admitted) (witness : BitTable admitted)
    (γ : Fin 17 → F128) :
    (∑ e, rowSum points witness e (foldTable admitted points γ e)) +
      bytecodeCoefficient γ .kappa =
    inputClaim admitted
      ⟨points, configuredOpeningsAt admitted (.base admitted) points witness⟩ γ +
      bytecodeCoefficient γ .entry *
        entryResidualAt admitted witness (EvalContext.slice points.x 0 6) := by
  rw [group_sum]
  unfold foldTable EvalContext.bytecodeFolds
  unfold EvalContext.factorPoint EvalContext.p EvalContext.aReg
  dsimp only [bytecodeContext]
  simp only [mle_bits, rowSum_add, rowSum_scale, rowSum_entry, rowSum_next]
  simp only [← mleAt_wordBit, rowSum_mle]
  simp only [rowSum_fetch, Tables.bytecodeCycleWeight, inputClaim, inputClaimOf, mul_add]
  have regroup (fields entry residual nextPC final κ : F128) :
      fields + (entry + residual) + (nextPC + final) + κ =
        fields + nextPC + entry + final + κ + residual := by ac_rfl
  rw [regroup]
  simp only [← add_assoc]
  rfl

/-- Unit draws recover each claim separately and detect the entry residual at index 14. -/
private theorem recover_claims (points : Points admitted) (v w : Claims) (residual : F128)
    (h : ∀ γ, inputClaim admitted ⟨points, v⟩ γ = inputClaim admitted ⟨points, w⟩ γ +
      bytecodeCoefficient γ .entry * residual) : v = w ∧ residual = 0 := by
  have basis (i : ℕ) := h (fun j => if j.val = i then 1 else 0)
  simp only [inputClaim, inputClaimOf, bytecodeCoefficient, coeff, Vector.getElem_ofFn] at basis
  rw [claims_eq]
  refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_⟩
  · simpa using (basis 0).symm
  · simpa using (basis 1).symm
  · simpa using (basis 2).symm
  · simpa using (basis 3).symm
  · simpa using (basis 4).symm
  · simpa using (basis 5).symm
  · simpa using (basis 6).symm
  · simpa using (basis 7).symm
  · simpa using (basis 8).symm
  · simpa using (basis 9).symm
  · simpa using (basis 10).symm
  · simpa using (basis 11).symm
  · simpa using (basis 12).symm
  · simpa using (basis 13).symm
  · simpa using (basis 15).symm
  · simpa using (basis 14).symm

/-- The input language holds exactly when the final row halts and the tested identity holds for
every choice of coefficients. -/
theorem inputLanguage_iff_identity : InputLanguageIffIdentity := by
  intro admitted record witness
  change haltCheck admitted = true ∧ ClaimsHold admitted record witness ∧
    entryResidualAt admitted witness (EvalContext.slice record.points.x 0 6) = 0 ↔ _
  refine and_congr_right fun hHalt => ?_
  rw [claims_iff]
  unfold ReadAddressIdentity
  simp only [sum_factors record.points witness _ hHalt, sum_folds]
  constructor
  · rintro ⟨hClaims, hEntry⟩ γ
    simp only [inputClaim, inputClaimOf, hClaims, hEntry, mul_zero, add_zero]
  · exact recover_claims record.points record.claims _ _

end BinaryJoltQed.Piop.Memory.Bytecode
