import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Mirror

/-!
# Proofs about the bytecode read-address batch for a native configuration

## Main statements

* `configured_base_agrees`: proof of `ConfiguredBaseAgrees`.
* `configured_folds_at_base`: proof of `ConfiguredFoldsAtBase`.
* `configured_added_claims_fetched`: proof of `ConfiguredAddedClaimsFetched`.
* `configured_identity_iff_openings`: proof of `ConfiguredIdentityIffOpenings`.
* `configured_entries_of_residuals`: proof of `ConfiguredEntriesOfResiduals`.
* `configured_folds_agree`: proof of `ConfiguredFoldsAgree`.
* `configured_address_claim_eq_opening`: proof of `ConfiguredAddressClaimEqOpening`.
* `configured_complete`: proof of `ConfiguredComplete`.
* `configured_round_by_round_sound`: proof of `ConfiguredRoundByRoundSound`.
* `configured_knowledge_sound`: proof of `ConfiguredKnowledgeSound`, from round-by-round
  soundness.
-/

namespace BinaryJoltQed.Piop.Memory.Bytecode

open Interactive Interaction OracleComp Sumcheck
open CPoly (CMvPolynomial)
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages.Memory.Bytecode (haltCheck coeff)
open EvalContext (mleAt)
open Protocol.Tables (BytecodeGroup)
open HostComposition
open scoped ENNReal Interactive.Choreo.ProtocolNotation

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

open private mle_add mle_ite mle_zero mle_sheet_lane
  from BinaryJoltQed.Verifier.Stages.Memory.Bytecode.Folds
open private variant_lanes flag_valid flag_invalid from BinaryJoltQed.Protocol.SheetReading
open private mle_scale mle_sum mle_fold eval_fixed rowSum rowSum_add rowSum_scale rowSum_fetch
  rowSum_mle rowSum_entry rowSum_next group_sum recover_claims
  from BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Language
open private base_fold base_draw_iff table_vertex eval_slice polynomial_sound failed_mirror
  reportClaim afterScale from BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Mirror

variable {admitted : Admitted}

/-- At the base native configuration the configured tables are the RV64I ones. -/
theorem configured_folds_at_base : ConfiguredFoldsAtBase := by
  intro admitted points γ
  exact ⟨base_fold points γ, rfl, rfl, fun _ _ _ => rfl⟩

/-! ## Separating the input claims -/

/-- A draw supported on the extra positions leaves just the two router terms. -/
private theorem added_equation {native : NativeConfiguration admitted} {occ : Occupancy}
    {record : ConfiguredInput admitted native occ} {witness : BitTable admitted}
    (hid : ConfiguredReadAddressIdentity admitted native occ record witness)
    (γ : Fin (17 + addedDraws native occ) → F128) (hz : nativeCoefficients γ = fun _ => 0) :
    adviceCoefficient native occ γ * record.adviceClaim.value +
      straddleCoefficient native occ γ * record.straddleValue.value =
    adviceCoefficient native occ γ *
        rowSum record.base.points witness .router (adviceRowTable native) +
      straddleCoefficient native occ γ *
        rowSum record.base.points witness .router (straddleRowTable native) := by
  have h := hid γ
  rw [Finset.sum_comm, Fintype.sum_option, group_sum] at h
  have hzero (c : BytecodeChallenge) : bytecodeCoefficient (nativeCoefficients γ) c = 0 := by
    rw [hz]
    cases c <;> rfl
  simp only [configuredInputClaim, inputClaimOf, configuredFactors, configuredFoldTable,
    hzero, zero_mul, zero_add, one_mul, Finset.sum_const_zero, add_zero] at h
  simpa only [rowSum, routerAddedTable, add_mul, Finset.sum_add_distrib, mul_assoc,
    Finset.mul_sum] using h

/-- Under the configured identity, the added claims are their fetched values. -/
theorem configured_added_claims_fetched : ConfiguredAddedClaimsFetched := by
  intro admitted native occ record witness hid
  have basis (i : ℕ) := added_equation hid (fun j => if j.val = 17 + i then 1 else 0) (by
    funext j
    exact ite_eq_right (show j.val ≠ 17 + i by omega))
  constructor
  · intro ha
    have h := basis 0
    cases hs : occ.straddle <;>
      simpa [adviceCoefficient, straddleCoefficient, addedCoefficient, addedDraws,
        ha, hs, rowSum] using h
  · intro hs
    have h := basis native.configuration.adv.toNat
    cases ha : native.configuration.adv <;>
      simpa [adviceCoefficient, straddleCoefficient, addedCoefficient, addedDraws,
        ha, hs, rowSum] using h

/-- A halt selector certifies validity because an invalid row has no set selector. -/
private theorem configured_halt {native : NativeConfiguration admitted}
    (hh : configuredHaltCheck admitted native = true) :
    Constraints.Run.FinalRowHalts native.configuration admitted.widths native.pub
      admitted.statement.panic := by
  unfold configuredHaltCheck at hh
  split at hh
  · cases hh
  · rename_i f hf
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hh
    obtain ⟨⟨hs, hi⟩, hr⟩ := hh
    refine ⟨native.pcRange, f, hf, ?_, hs, hi, hr⟩
    obtain ⟨q, hq, -⟩ := hs
    by_contra hv
    have hinvalid := native.encoded.invalid f (by simpa [NativeConfiguration.pub] using hv)
    exact Bool.noConfusion (hq.symm.trans (hinvalid.1 q))

/-- The final row contributes exactly the membership coefficient to the row sum. -/
private theorem configured_membership {native : NativeConfiguration admitted}
    (hh : configuredHaltCheck admitted native = true) (κ : F128) :
    (∑ k, κ * eqFinalOf native.pub (Protocol.bits k) * configuredLaneSumTable admitted native k) =
      κ := by
  obtain ⟨_, f, hf, hv, _⟩ := configured_halt hh
  have hsheet := Protocol.Configured.sheetReading_valid (R := F128) native.configuration
    admitted.lowestAddress.toBitVec native.pub native.encoded f
  rw [hv] at hsheet
  have hlane : configuredLaneSumTable admitted native f = 1 := by
    refine Eq.trans ?_ hsheet
    unfold configuredLaneSumTable SheetReading.Configured.valid
    refine Finset.sum_congr rfl fun y _ => ?_
    exact (Protocol.Configured.sheetRow_lane _ _ _ f y.val
      (variantLane native.configuration y).isLt).symm
  simp [eqFinalOf, hf, eq_bits, hlane]

-- Normalizing the fifteen fetched fields together expands all five fold expressions.
set_option maxHeartbeats 600000 in
/-- Pairing each fold with its cycle weights gives the fetched claims and the entry error. -/
private theorem configured_row_sum (native : NativeConfiguration admitted) (occ : Occupancy)
    (record : ConfiguredInput admitted native occ) (witness : BitTable admitted)
    (hh : configuredHaltCheck admitted native = true)
    (γ : Fin (17 + addedDraws native occ) → F128) :
    configuredRowSum native occ record witness γ =
      inputClaim admitted
        ⟨record.base.points, configuredOpeningsAt admitted native record.base.points witness⟩
        (nativeCoefficients γ) +
      bytecodeCoefficient (nativeCoefficients γ) .entry *
        entryResidualAt admitted witness (EvalContext.slice record.base.points.x 0 6) +
      adviceCoefficient native occ γ *
        rowSum record.base.points witness .router (adviceRowTable native) +
      straddleCoefficient native occ γ *
        rowSum record.base.points witness .router (straddleRowTable native) := by
  have hpc : native.pub.pc = admitted.pub.pc := rfl
  unfold configuredRowSum
  rw [Finset.sum_comm, Fintype.sum_option, add_comm]
  simp only [configuredFactors, one_mul, configured_membership hh]
  change (∑ e, rowSum record.base.points witness e
    (configuredFoldTable admitted native occ record.base.points γ e)) + _ = _
  rw [group_sum]
  unfold configuredFoldTable
  simp only [routerAddedTable, hpc, rowSum_add, rowSum_scale,
    rowSum_entry, rowSum_next]
  simp only [← mleAt_wordBit, rowSum_mle]
  simp only [rowSum_fetch, Tables.bytecodeCycleWeight, inputClaim, inputClaimOf, mul_add]
  have regroup (router a s read value entry residual nextPC final κ : F128) :
      router + (a + s) + read + value + (entry + residual) + (nextPC + final) + κ =
        router + read + value + nextPC + entry + final + κ + residual + a + s := by ac_rfl
  rw [regroup]
  simp only [← add_assoc]
  unfold configuredOpeningsAt EvalContext.factorPoint EvalContext.p EvalContext.aReg
  dsimp only [bytecodeContext]
  rfl

/-- After the halt check, the identity tests the individual claims and the entry residual. -/
theorem configured_identity_iff_openings : ConfiguredIdentityIffOpenings := by
  intro admitted native occ record witness hh
  let points := record.base.points
  let actual := configuredOpeningsAt admitted native points witness
  let residual := entryResidualAt admitted witness (EvalContext.slice points.x 0 6)
  let added := (native.configuration.adv = true →
      record.adviceClaim.value = rowSum points witness .router (adviceRowTable native)) ∧
    (occ.straddle = true →
      record.straddleValue.value = rowSum points witness .router (straddleRowTable native))
  have hclaims : ConfiguredClaimsHold admitted native occ record witness ↔
      record.base.claims = actual ∧ added := by
    simp only [added, rowSum_fetch, Tables.bytecodeCycleWeight]
    rfl
  have hdraw (ha : added) (γ : Fin (17 + addedDraws native occ) → F128) :
      configuredInputClaim admitted native occ record γ =
          configuredRowSum native occ record witness γ ↔
        inputClaim admitted record.base (nativeCoefficients γ) =
          inputClaim admitted ⟨points, actual⟩ (nativeCoefficients γ) +
            bytecodeCoefficient (nativeCoefficients γ) .entry * residual := by
    have hadv : adviceCoefficient native occ γ * record.adviceClaim.value =
        adviceCoefficient native occ γ * rowSum points witness .router (adviceRowTable native) := by
      by_cases h : native.configuration.adv = true
      · rw [ha.1 h]
      · simp [adviceCoefficient, h]
    have hstr : straddleCoefficient native occ γ * record.straddleValue.value =
        straddleCoefficient native occ γ * rowSum points witness .router (straddleRowTable native) := by
      by_cases h : occ.straddle = true
      · rw [ha.2 h]
      · simp [straddleCoefficient, h]
    rw [configured_row_sum native occ record witness hh, configuredInputClaim, hadv, hstr]
    exact (add_left_inj _).trans (add_left_inj _)
  rw [hclaims]
  constructor
  · intro hid
    have ha : added := configured_added_claims_fetched admitted native occ record witness hid
    have hbase := recover_claims points record.base.claims actual residual (by
      intro δ
      let γ := Fin.append δ (fun _ : Fin (addedDraws native occ) => (0 : F128))
      have hγ : nativeCoefficients γ = δ := funext fun i => Fin.append_left ..
      simpa only [hγ] using (hdraw ha γ).mp (hid γ))
    exact ⟨⟨hbase.1, ha⟩, hbase.2⟩
  · rintro ⟨⟨hc, ha⟩, he⟩ γ
    apply (hdraw ha γ).mpr
    change residual = 0 at he
    rw [he, mul_zero, add_zero, ← hc]

/-- The halt check and the entry residual give the configured machine equations. -/
theorem configured_entries_of_residuals : ConfiguredEntriesOfResiduals := by
  intro admitted native witness hh he
  refine ⟨?_, configured_halt hh⟩
  change EntryPc admitted.widths (fieldTable witness) admitted.pub
  intro i
  simpa [entryResidualAt, eq_bits, sub_eq_zero] using he i

/-! ## Reading the configured sheet -/

section Columns

open BinaryJoltQed.Bytecode (Variant)
open Protocol.Configured (variantCount variantAt sheetRow)
open SheetReading (lane)

variable (native : NativeConfiguration admitted)

/-- The scan of a valid row returns its unique selected variant. -/
private theorem selected_variant (k : Fin (2 ^ admitted.logKBytecode)) {q : Fin (2 ^ 6)}
    {v : Variant} (hv : variantAt native.configuration q.val = some v)
    (hq : ∀ j, native.pub.variant k j = decide (j = q)) :
    rowVariant native k = some v := by
  cases h : rowVariant native k with
  | none =>
    unfold rowVariant at h
    have hn := List.findSome?_eq_none_iff.mp h q (List.mem_finRange q)
    simp [hq, hv] at hn
  | some u =>
    unfold rowVariant at h
    obtain ⟨j, _, hj⟩ := List.exists_of_findSome?_eq_some h
    by_cases hjq : j = q
    · simpa [hjq, hq, hv] using hj.symm
    · simp [hq, hjq] at hj

/-- The advice flag and straddle tag use the same one-hot selector, or zero on invalid rows. -/
private theorem added_readings (k : Fin (2 ^ admitted.logKBytecode)) :
    let row : Fin 256 → F128 := Protocol.Configured.sheetRow native.configuration
      admitted.lowestAddress.toBitVec native.pub k
    SheetReading.Configured.flag (R := F128) native.configuration
      (fun variant : Variant => decide (variant = .ADVICE)) row = adviceRowTable native k ∧
    (∑ q : Fin (variantCount native.configuration),
      straddleTag native.configuration (variantAt native.configuration q.val) *
        lane (R := F128) row q.val) =
      straddleRowTable native k := by
  have hEnc : Protocol.Configured.RowsEncoded native.configuration admitted.lowestAddress.toBitVec
      native.pub := native.encoded
  dsimp only [adviceRowTable, straddleRowTable]
  cases hk : native.pub.valid k
  · have hr : rowVariant native k = none := by
      apply List.findSome?_eq_none_iff.mpr
      intro j _
      simp [(hEnc.invalid k hk).1]
    rw [hr, flag_invalid _ _ _ k hk]
    refine ⟨rfl, ?_⟩
    simp only [Protocol.Configured.sheetRow_invalid _ _ _ k hk, mul_zero, Finset.sum_const_zero]
    rfl
  · obtain ⟨q, v, hv, hq, _⟩ := hEnc.kinds k hk
    rw [selected_variant native k hv hq, flag_valid _ _ _ k hk hv hq]
    refine ⟨by simp, ?_⟩
    let pos : Fin (variantCount native.configuration) :=
      ⟨q.val, Protocol.Configured.variantAt_lt _ hv⟩
    rw [Finset.sum_eq_single pos]
    · rw [variant_lanes _ _ _ k hk hq pos]
      simp [pos, hv]
    · intro j _ hj
      rw [variant_lanes _ _ _ k hk hq j, ite_eq_right (fun he => hj (Fin.ext he)), mul_zero]
    · simp

/-- Interpolation of the address and selector coordinates commutes. -/
private theorem mle_swap {b n : ℕ} (u : Fin b → F128) (x : Fin n → F128)
    (f : Fin (2 ^ b) → Fin (2 ^ n) → F128) :
    mleAt u (fun k => mleAt x (f k)) = mleAt x (fun j => mleAt u (fun k => f k j)) := by
  simp only [mleAt, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _

/-- The geometric PC lift at the next base gives the fall-through PC on every row. -/
private theorem ft_geometry (p : Fin 6 → F128) (x : Fin admitted.logKBytecode → F128) :
    Exec.pcLift (fun i => Protocol.eq p (Protocol.bits i)) (Array.ofFn x)
        (native.pub.pcBase + 4#64) = mleAt x (fun k => lift (native.pub.ft k) p) := by
  rw [Exec.pcLift_eq]
  have hbase (k : ℕ) : native.pub.pcBase + 4#64 + BitVec.ofNat 64 (4 * k) =
      native.pub.pcBase + BitVec.ofNat 64 (4 * k) + 4#64 := by
    rw [BitVec.add_assoc, BitVec.add_assoc, BitVec.add_comm (4#64)]
  simp only [lift, Tables.PublicRows.ft, Tables.PublicRows.pc, hbase, Tables.ofBool]
  rfl

-- Each group combines several selector and address interpolations on the same 256 columns.
set_option maxHeartbeats 600000 in
/-- Linear readings of the interpolated columns give the extension of each weighted group. -/
private theorem folds_at (occ : Occupancy) (points : Points admitted)
    (γ : Fin (17 + addedDraws native occ) → F128) (x : Fin admitted.logKBytecode → F128) :
    configuredFoldsAt admitted native occ points γ x =
      fun e => mleAt x (configuredFoldTable admitted native occ points γ e) := by
  have hEnc : Protocol.Configured.RowsEncoded native.configuration admitted.lowestAddress.toBitVec
      native.pub := native.encoded
  have hbase : admitted.program.pcBase.toBitVec = native.pub.pcBase := rfl
  have hpc (p : Fin 6 → F128) :
      Exec.pcLift (fun i => Protocol.eq p (Protocol.bits i)) (Array.ofFn x) native.pub.pcBase =
        mleAt x (fun k => lift (native.pub.pc k) p) := Exec.pcLift_eq _ _ _
  have hadv (k) := (added_readings native k).1
  have hstr (k) := (added_readings native k).2
  funext e
  unfold configuredFoldsAt configuredFoldsFromColumns configuredFoldTable
  cases e <;> simp only [hbase, hpc, ft_geometry, routerAddedTable]
  case entry => rw [mle_scale]; rfl
  case next => rw [mle_scale]; rfl
  case router =>
    unfold EvalContext.factorPoint
    dsimp only [KindFactor.bits, EvalContext.p, bytecodeContext]
    simp only [← mleAt_wordBit, Tables.wordBit, ← hadv, ← hstr,
      ← Protocol.Configured.sheetReading_imm _ _ _ hEnc,
      ← Protocol.Configured.sheetReading_pcImm _ _ _ hEnc,
      ← Protocol.Configured.sheetReading_variant _ _ _ hEnc,
      ← Protocol.Configured.sheetReading_shiftKind _ _ _ hEnc,
      ← Protocol.Configured.sheetReading_accessKind _ _ _ hEnc,
      ← Protocol.Configured.sheetReading_keyKind _ _ _ hEnc,
      ← Protocol.Configured.sheetReading_branch _ _ _ hEnc]
    simp only [mle_add x, mle_scale x, mle_swap x]
    simp only [SheetReading.Configured.imm, SheetReading.Configured.pcImm,
      SheetReading.Configured.variant, SheetReading.Configured.kind, SheetReading.Configured.flag,
      SheetReading.Configured.valid, mle_sheet_lane x, mle_add x, mle_scale x, mle_sum x,
      mle_ite x, mle_zero x, ← add_assoc]
    rfl
  case read =>
    simp only [← Protocol.Configured.sheetReading_rs1Ra _ _ _ hEnc,
      ← Protocol.Configured.sheetReading_rs2Ra _ _ _ hEnc,
      ← Protocol.Configured.sheetReading_rdWa _ _ _ hEnc]
    simp only [mle_add x, mle_scale x, mle_swap x, SheetReading.Configured.register,
      SheetReading.Configured.valid, mle_sheet_lane x, mle_sum x, mle_ite x]
    rfl
  case value =>
    simp only [← Protocol.Configured.sheetReading_store _ _ _ hEnc,
      ← Protocol.Configured.sheetReading_rdWa _ _ _ hEnc]
    simp only [mle_add x, mle_scale x, mle_swap x, SheetReading.Configured.register,
      SheetReading.Configured.flag, SheetReading.Configured.valid, mle_sheet_lane x, mle_sum x,
      mle_ite x, mle_zero x]
    rfl

end Columns

/-- The five folds reconstructed from columns agree with the configured row extensions. -/
theorem configured_folds_agree : ConfiguredFoldsAgree := by
  intro admitted native occ output
  exact congrArg (fun f : BytecodeGroup → F128 => #v[f .router, f .read, f .value, f .entry, f .next])
    (folds_at native occ output.points output.coefficients output.aBc)

/-- The configured address claim is the opening that the cycle reduction checks. -/
theorem configured_address_claim_eq_opening : ConfiguredAddressClaimEqOpening := by
  intro admitted native occ points γ x witness
  rw [folds_at]
  simp only [configuredAddressClaimAt, ← mle_scale]
  exact (mle_sum x (fun e k => mleAt x (configuredFoldTable admitted native occ points γ e) *
    readTable admitted points witness e k)).symm

/-! ## The configured sum-check -/

section Rounds

variable {native : NativeConfiguration admitted} {occ : Occupancy}
  (record : ConfiguredInput admitted native occ) (bits : BitTable admitted)
  (γ : Fin (17 + addedDraws native occ) → F128) (β : F128)

/-- The coefficient draw specializes the identity to one equation. -/
private def DrawCorrect : Prop :=
  configuredInputClaim admitted native occ record γ = configuredRowSum native occ record bits γ

/-- At the last round both factors of each product are evaluated at the address point. -/
private theorem configured_terminal_iff (native : NativeConfiguration admitted) (occ : Occupancy)
    (points : Points admitted) (γ : Fin (17 + addedDraws native occ) → F128)
    (β c : F128) (a : AddressCoordinates admitted 0) (witness : BitTable admitted) :
    ((c, a), witness) ∈ (configuredSummand admitted native occ points γ β).language ![0, 1] 0 ↔
      configuredTerminalValue admitted native occ γ β
        (configuredAddressClaimAt admitted native occ points γ (addressPoint a) witness)
        (addressPoint a) = c := by
  let x := addressPoint a
  have hFinal : mleAt x (fun k => eqFinalOf native.pub (Protocol.bits k)) =
      eqFinalOf native.pub x := by
    unfold eqFinalOf
    cases native.pub.finalRow <;> simp [mleAt, eq_bits]
  have hLanes := mle_sum x (fun y => configuredColumnTable admitted native
    (variantLane native.configuration y))
  refine ((configuredSummand admitted native occ points γ β).mem_language_zero ![0, 1]
    c a witness).trans ?_
  change (productPolynomial admitted (configuredFactors admitted native occ points γ β witness) a).eval
    Fin.elim0 = c ↔ _
  rw [productPolynomial, CMvPolynomial.eval_sum, Fintype.sum_option]
  simp only [CMvPolynomial.eval_mul, eval_fixed a, configuredFactors,
    configuredTerminalValue, terminalValueOf, configuredAddressClaimAt]
  unfold x at hFinal hLanes
  unfold configuredLaneSumTable
  rw [hLanes, mle_scale, hFinal, add_comm, mul_add, Finset.mul_sum (a := β)]
  simp only [mle_scale, mul_assoc]

/-- The initial Sum-check claim is precisely the row identity multiplied by the batch weight. -/
private theorem configured_initial_iff :
    ((β * configuredInputClaim admitted native occ record γ, initialCoordinates admitted), bits) ∈
        (configuredSummand admitted native occ record.base.points γ β).language ![0, 1]
          admitted.logKBytecode ↔
      β = 0 ∨ DrawCorrect record bits γ := by
  refine ((configuredSummand admitted native occ record.base.points γ β).mem_language
    ![0, 1] (β * configuredInputClaim admitted native occ record γ)
    (initialCoordinates admitted) bits).trans ?_
  change (∑ v : Fin admitted.logKBytecode → Fin 2,
    (productPolynomial admitted (configuredFactors admitted native occ record.base.points γ β bits)
      (initialCoordinates admitted)).eval ((![0, 1] : Fin 2 → F128) ∘ v)) = _ ↔ _
  unfold DrawCorrect configuredRowSum
  rw [or_comm, ← mul_eq_mul_left_iff, eq_comm]
  rw [← Equiv.sum_comp finFunctionFinEquiv, Finset.mul_sum]
  refine iff_of_eq (congrArg (β * configuredInputClaim admitted native occ record γ = ·) ?_)
  refine Finset.sum_congr rfl fun v _ => ?_
  rw [productPolynomial, CMvPolynomial.eval_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [CMvPolynomial.eval_mul, initialCoordinates, table_vertex, table_vertex]
  cases t <;> simp [configuredFactors, mul_assoc]

/-- The prover reports the address opening and the verifier checks the terminal equation. -/
private noncomputable def configuredReport {native : NativeConfiguration admitted} {occ : Occupancy}
    (points : Points admitted) (γ : Fin (17 + addedDraws native occ) → F128) (β : F128) :
    Choreo.OracleScript (F128 × AddressCoordinates admitted 0) (bitsOracle admitted)
      (ConfiguredOutput admitted native occ) (bitsOracle admitted) addressClaimProtocolSpec Unit Unit :=
  protocol
    input (c, a), oracles bits
    prover sends z : F128 := configuredAddressClaimAt admitted native occ points γ (addressPoint a) bits
    verifier checks "bytecode read address" :
      c = configuredTerminalValue admitted native occ γ β z (addressPoint a)
    output ⟨points, γ, addressPoint a, z⟩, oracles bits

/-- The rounds and final message after both coefficient draws. -/
private noncomputable def configuredRounds :
    Stage (bitsOracle admitted) (ConfiguredOutput admitted native occ)
      (PFunctor.FreeM.append (quadraticCodec.sumcheckProtocolSpec admitted.logKBytecode)
        fun _ => addressClaimProtocolSpec) :=
  ((configuredSummand admitted native occ record.base.points γ β).sumcheckWith ![0, 1] quadraticCodec
    admitted.logKBytecode Unit
    (β * configuredInputClaim admitted native occ record γ, initialCoordinates admitted)).bind
      (configuredReport (native := native) (occ := occ) record.base.points γ β)

/-- An honest report satisfies the terminal check and evaluates each zero residual to zero. -/
private theorem report_complete (c : F128) (a : AddressCoordinates admitted 0)
    (hc : ((c, a), bits) ∈
      (configuredSummand admitted native occ record.base.points γ β).language ![0, 1] 0)
    (hm : BytecodeMirrorsVanish admitted bits record.base.points.r₃) :
    HonestAt (configuredReport (native := native) (occ := occ) record.base.points γ β (c, a)) bits
      (fun out d => (out, d) ∈ configuredOutputLanguage admitted native occ) := by
  intro obs hobs
  have heq := ((configured_terminal_iff native occ record.base.points γ β c a bits).mp hc).symm
  simp only [configuredReport, Choreo.withInputOracles, Choreo.jointRunAux_send,
    Choreo.liftUnif_pure, pure_bind, Choreo.jointRunAux_finish,
    simulateQ_pure, mem_support_pure_iff] at hobs
  subst obs
  refine ⟨?_, rfl, ?_⟩
  · simp [OracleMap.weaken, Choreo.PrefixOf.map, OracleMap.comp, OracleMap.id, heq]
  · intro c hc
    change mirrorResidualAt admitted bits c record.base.points.r₃ (addressPoint a) = 0
    rw [eval_slice, hm c hc, _root_.map_zero]

/-- Perfect Sum-check completeness carries the vanishing polynomials on the unchanged table. -/
private theorem configuredRounds_complete (hid : DrawCorrect record bits γ)
    (hmir : BytecodeMirrorsVanish admitted bits record.base.points.r₃) :
    HonestAt (configuredRounds record γ β) bits
      (fun out d => (out, d) ∈ configuredOutputLanguage admitted native occ) := by
  let S := configuredSummand admitted native occ record.base.points γ β
  let inv : (k : ℕ) → S.Stmt k → (S.Oracle k).Data → Unit → Prop :=
    fun _ _ d _ => BytecodeMirrorsVanish admitted d record.base.points.r₃
  have hlaw : quadraticCodec.Lawful (Rule.grid ![0, 1]) :=
    (Codec.omitCoeff_lawful_iff _ _).mpr (Rule.coeffWeight_boolean_of_ne_zero (by decide))
  have hrounds := S.sumcheckWith_perfectlyComplete ![0, 1] quadraticCodec hlaw
    admitted.logKBytecode inv (fun _ _ _ _ => id)
  unfold configuredRounds
  refine honest_bind (mid := fun x d => ((x, d), ()) ∈ S.relation ![0, 1] inv 0) ?_ ?_
  · exact hrounds
      ((β * configuredInputClaim admitted native occ record γ, initialCoordinates admitted), bits) ()
      ⟨(configured_initial_iff record bits γ β).mpr (.inr hid), hmir⟩
  · rintro ⟨c, a⟩ d ⟨hc, hm⟩
    exact report_complete record d γ β c a hc hm

/-- The configured batch is complete with error 0. -/
theorem configured_complete : ConfiguredComplete := by
  intro admitted native occ oracle
  refine Choreo.oracleReduction_completeness_of_jointRun _ _ _ ?_ oracle
  rintro ⟨record, bits⟩ ⟨⟩ ⟨hh, hid, hmir⟩ obs hobs
  change obs ∈ support ((Choreo.check "final row halts"
    (decide (configuredHaltCheck admitted native = true))
    (Choreo.challenge _ fun γ => Choreo.challenge _ fun β => configuredRounds record γ β))
      |>.jointRunAux () bits true) at hobs
  simp only [Choreo.jointRunAux_check, hh, decide_true, Bool.and_true,
    Choreo.jointRunAux_challenge, mem_support_bind_iff,
    Choreo.support_simulateQ_liftChalChallenge, mem_support_pure_iff] at hobs
  obtain ⟨γ, _, _, ⟨β, _, o, ho, rfl⟩, rfl⟩ := hobs
  exact configuredRounds_complete record bits γ β (hid γ) hmir o ho

/-- A false identity can pass the joint draw only on the exceptional hyperplane. -/
private theorem draw_sound :
    SoundAt (p := configuredCoefficientProtocolSpec (addedDraws native occ))
      (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹)
      ((record, bits) ∈ configuredInputLanguage admitted native occ)
      (fun tr => configuredHaltCheck admitted native = true ∧ DrawCorrect record bits tr.1 ∧
        BytecodeMirrorsVanish admitted bits record.base.points.r₃) := by
  let next := fun γ => configuredHaltCheck admitted native = true ∧ DrawCorrect record bits γ ∧
    BytecodeMirrorsVanish admitted bits record.base.points.r₃
  refine RBRSoundnessTree.toRbrSoundnessUsing _ _ _ _ _ fun _ hn =>
    .oracleChallenge next (fun _ => ?_) fun _ => .done fun h => h
  by_cases hid : ConfiguredReadAddressIdentity admitted native occ record bits
  · refine le_of_eq_of_le (prEvent_eq_zero_of_forall_not _ _ ?_) zero_le
    rintro _ ⟨hh, _, hm⟩
    exact hn ⟨hh, hid, hm⟩
  · exact le_trans (prEvent_mono _ _ _ fun _ h => h.2.1)
      (coefficient_error native occ record bits hid)

/-- Only a zero weight can erase a failure before the address rounds. -/
private theorem scale_sound :
    SoundAt (p := scaleProtocolSpec F128) (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹)
      (DrawCorrect record bits γ ∧ BytecodeMirrorsVanish admitted bits record.base.points.r₃)
      (fun tr => tr.1 = (0 : F128) ∨ DrawCorrect record bits γ ∧
        BytecodeMirrorsVanish admitted bits record.base.points.r₃) := by
  refine RBRSoundnessTree.toRbrSoundnessUsing _ _ _ _ _ fun _ hn =>
    .oracleChallenge (fun b : F128 => b = 0)
      (fun _ => (SampleableType.prEvent_uniformSample_eq_singleton (0 : F128)).le)
      fun _ => .done fun hb h => hn (h.resolve_left hb)

/-- The rounds append the address coordinates in order and preserve the oracle assignment. -/
private theorem fixed_address {n : ℕ} (r : Fin n → F128) (x : AddressCoordinates admitted n) :
    let S := configuredSummand admitted native occ record.base.points γ β
    (S.fixStmts r x).val = x.val ++ List.ofFn r ∧ (S.fixOracles r).f bits = bits := by
  induction n with
  | zero => exact ⟨by simp only [List.ofFn_zero, List.append_nil]; rfl, rfl⟩
  | succ n ih =>
    obtain ⟨hx, hd⟩ := ih (Fin.tail r) ⟨x.val ++ [r 0],
      Spartan.length_append_singleton_add _ _ x.property⟩
    refine ⟨hx.trans ?_, hd⟩
    simp only [List.ofFn_succ, List.append_assoc, List.singleton_append]
    rfl

/-- The address carried by the loop is the decoded challenge vector on every transcript. -/
private theorem rounds_output (target : F128)
    (tr : OracleTranscript (quadraticCodec.sumcheckProtocolSpec admitted.logKBytecode)) :
    let S := configuredSummand admitted native occ record.base.points γ β
    let n := admitted.logKBytecode
    let result := ((S.sumcheckWith ![0, 1] quadraticCodec n Unit
      (target, initialCoordinates admitted)).eval bits tr).2
    addressPoint result.1.2 =
      sumcheckChallenges F128 2 n (quadraticCodec.decodeTranscript ![0, 1] n target tr) ∧
      result.2 = bits := by
  let S := configuredSummand admitted native occ record.base.points γ β
  let n := admitted.logKBytecode
  let r := sumcheckChallenges F128 2 n (quadraticCodec.decodeTranscript ![0, 1] n target tr)
  obtain ⟨hx, hd⟩ := fixed_address record bits γ β r (initialCoordinates admitted)
  dsimp only
  erw [Summand.eval_sumcheckWith, Summand.eval_sumcheck_stmt, Summand.eval_sumcheck_data]
  refine ⟨?_, hd⟩
  change addressPoint (S.fixStmts r (initialCoordinates admitted)) = r
  have he : S.fixStmts r (initialCoordinates admitted) =
      (⟨List.ofFn r, by simp [n]⟩ : AddressCoordinates admitted 0) := Subtype.ext hx
  rw [he]
  funext i
  simp [addressPoint]

/-- A true final address opening and the verifier's check imply the terminal Sum-check claim. -/
private theorem report_sound (x : F128 × AddressCoordinates admitted 0) :
    SoundAt (p := addressClaimProtocolSpec) (fun _ => 0)
      (((x, bits) ∈
        (configuredSummand admitted native occ record.base.points γ β).language ![0, 1] 0) ∧
        BytecodeMirrorsVanishAt admitted bits record.base.points.r₃ (addressPoint x.2))
      (Valid (configuredReport (native := native) (occ := occ) record.base.points γ β x) bits
        (fun out d => (out, d) ∈ configuredOutputLanguage admitted native occ)) := by
  obtain ⟨c, a⟩ := x
  refine SoundAt.direct ?_
  rintro ⟨z, ⟨⟩⟩ h
  have hcheck :
      decide (c = configuredTerminalValue admitted native occ γ β z (addressPoint a)) = true :=
    h.1 ⟨"bytecode read address", _⟩ (List.mem_cons_self ..)
  have hz :
      z = configuredAddressClaimAt admitted native occ record.base.points γ (addressPoint a) bits := h.2.1
  refine ⟨(configured_terminal_iff native occ record.base.points γ β c a bits).mpr ?_, h.2.2⟩
  rw [← hz]
  exact (of_decide_eq_true hcheck).symm

/-- One failed condition suffices, so the same round errors cover both the sum and mirrors. -/
private theorem configuredRounds_sound :
    SoundAt (errors (quadraticCodec.sumcheckRbrError admitted.logKBytecode)
      (q := addressClaimProtocolSpec) (fun _ => 0))
      (β = 0 ∨ DrawCorrect record bits γ ∧
        BytecodeMirrorsVanish admitted bits record.base.points.r₃)
      (Valid (configuredRounds record γ β) bits
        (fun out d => (out, d) ∈ configuredOutputLanguage admitted native occ)) := by
  let S := configuredSummand admitted native occ record.base.points γ β
  let n := admitted.logKBytecode
  let target := β * configuredInputClaim admitted native occ record γ
  let x : F128 × S.Stmt n := (target, initialCoordinates admitted)
  unfold configuredRounds
  refine sound_bind (mid := fun y d => (y, d) ∈ S.language ![0, 1] 0 ∧
    BytecodeMirrorsVanishAt admitted d record.base.points.r₃ (addressPoint y.2)) ?_ ?_
  · by_cases hm : BytecodeMirrorsVanish admitted bits record.base.points.r₃
    · have hs := S.sumcheckWith_rbrSoundness ![0, 1] quadraticCodec n
      refine (soundAt_of_verifier hs x bits).mono ?_ fun _ h => ⟨h.1, h.2.1⟩
      intro hin
      exact ((configured_initial_iff record bits γ β).mp hin).imp_right fun hid => ⟨hid, hm⟩
    · obtain ⟨p, hp, hd, heval⟩ := failed_mirror bits record.base.points.r₃ hm
      refine (polynomial_sound quadraticCodec ![0, 1] target p hd).mono
        (fun hz => (hp hz).elim) ?_
      intro tr h
      obtain ⟨ha, hb⟩ := rounds_output record bits γ β target tr
      have hmir := h.2.2
      erw [hb, ha] at hmir
      exact heval _ hmir
  · intro tr
    exact report_sound record _ γ β _

/-- The configured batch is round-by-round sound with the errors of `configuredRoundError`. -/
theorem configured_round_by_round_sound : ConfiguredRoundByRoundSound := by
  intro admitted native occ
  refine verifier_of_soundAt ?_
  intro record bits
  let tailSpec := PFunctor.FreeM.append (quadraticCodec.sumcheckProtocolSpec admitted.logKBytecode)
    fun _ => addressClaimProtocolSpec
  let tailError := errors (quadraticCodec.sumcheckRbrError admitted.logKBytecode)
    (q := addressClaimProtocolSpec) (fun _ => 0)
  by_cases hh : configuredHaltCheck admitted native = true
  · refine (draw_sound record bits).append
      (q := PFunctor.FreeM.append (scaleProtocolSpec F128) fun _ => tailSpec)
      (f := errors (p := scaleProtocolSpec F128) (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹)
        tailError) ?_
    rintro ⟨γ, ⟨⟩⟩
    refine ((scale_sound record bits γ).mono (fun h => ⟨hh, h⟩) (fun _ => id)).append
      (q := tailSpec) (f := tailError) ?_
    rintro ⟨β, ⟨⟩⟩
    refine (configuredRounds_sound record bits γ β).mono id ?_
    intro tr h
    exact ⟨fun _ hm => h.1 _ (List.mem_cons_of_mem _ hm), h.2⟩
  · refine SoundAt.direct fun tr h => ?_
    have hcheck : decide (configuredHaltCheck admitted native = true) = true :=
      h.1 ⟨"final row halts", decide (configuredHaltCheck admitted native = true)⟩
        (List.mem_cons_self ..)
    exact (hh (of_decide_eq_true hcheck)).elim

end Rounds

/-- The two reports read the same last message after any common prefix of address rounds. -/
private theorem base_reports (points : Points admitted) (γ : Fin 17 → F128) (β : F128)
    {spec : OracleProtocolSpec}
    (rounds : Stage (bitsOracle admitted) (F128 × AddressCoordinates admitted 0) spec)
    (witness : BitTable admitted)
    (tail : OracleTranscript (PFunctor.FreeM.append spec fun _ => addressClaimProtocolSpec)) :
    let left := (rounds.bind (configuredReport (native := .base admitted) (occ := .base)
      points γ β)).eval witness tail
    let right := (rounds.bind (reportClaim points γ β)).eval witness tail
    left.1 = right.1 ∧
      left.2.1 =
        ⟨right.2.1.points, right.2.1.coefficients, right.2.1.aBc, right.2.1.addressClaim⟩ ∧
      left.2.2 = right.2.2 := by
  obtain ⟨t, ⟨z, ⟨⟩⟩, rfl⟩ : ∃ t : OracleTranscript spec,
      ∃ last : OracleTranscript addressClaimProtocolSpec,
      tail = Generic.Transcript.append spec (fun _ => addressClaimProtocolSpec) t last :=
    ⟨_, _, (Generic.Transcript.append_split spec (fun _ => addressClaimProtocolSpec) tail).symm⟩
  dsimp only
  rw [Choreo.eval_bind, Choreo.eval_bind]
  exact ⟨rfl, rfl, rfl⟩

/-- At the base native configuration the configured batch is `protocol`. -/
theorem configured_base_agrees : ConfiguredBaseAgrees := by
  intro admitted record witness tr
  obtain ⟨γ, β, tail⟩ := tr
  let input : ConfiguredInput admitted (.base admitted) .base := ⟨record, (), ()⟩
  let left := (configuredRounds input γ β).eval witness tail
  let right := (afterScale record γ β).eval witness tail
  have hagree : left.1 = right.1 ∧
      left.2.1 =
        ⟨right.2.1.points, right.2.1.coefficients, right.2.1.aBc, right.2.1.addressClaim⟩ ∧
      left.2.2 = right.2.2 := by
    have hclaim : configuredInputClaim admitted (.base admitted) .base input γ =
        inputClaim admitted record γ := by
      change inputClaim admitted record γ + 0 * 0 + 0 * 0 = _
      simp
    have hfactors : configuredFactors admitted (.base admitted) .base record.points γ β =
        summandFactors admitted record.points γ β := by
      funext d t
      cases t with
      | none => rfl
      | some e => simp only [configuredFactors, base_fold, summandFactors]
    unfold left right configuredRounds afterScale configuredSummand addressSummand
    rw [hclaim]
    dsimp only [input]
    rw [hfactors]
    exact base_reports record.points γ β _ witness tail
  refine ⟨?_, hagree.2.1, hagree.2.2, ?_, ?_⟩
  · exact congrArg (fun checks => List.map Choreo.VerifierCheck.holds
      (⟨"final row halts", decide (haltCheck admitted = true)⟩ :: checks)) hagree.1
  · have hid : ConfiguredReadAddressIdentity admitted (.base admitted) .base input witness ↔
        ReadAddressIdentity admitted record witness :=
      forall_congr' (fun δ => base_draw_iff record witness δ)
    change haltCheck admitted = true ∧
        ConfiguredReadAddressIdentity admitted (.base admitted) .base input witness ∧
        BytecodeMirrorsVanish admitted witness record.points.r₃ ↔
      (record, witness) ∈ inputLanguage admitted ∧
        BytecodeMirrorsVanish admitted witness record.points.r₃
    rw [hid, inputLanguage_iff_identity, and_assoc]
  · intro output
    have hz : configuredAddressClaimAt admitted (.base admitted) .base output.points
        output.coefficients output.aBc witness =
        addressClaimAt admitted output.points output.coefficients output.aBc witness := by
      simp only [configuredAddressClaimAt, base_fold, mle_fold, ← mle_scale]
      exact (mle_sum output.aBc (fun e k =>
        (bytecodeContext admitted output.points output.coefficients output.aBc).bytecodeFolds e *
        readTable admitted output.points witness e k)).symm
    exact and_congr (iff_of_eq (congrArg (output.addressClaim = ·) hz)) Iff.rfl

/-- The configured batch is round-by-round knowledge sound with an empty auxiliary witness. -/
theorem configured_knowledge_sound : ConfiguredKnowledgeSound :=
  fun admitted native occupancy =>
    Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
      (configured_round_by_round_sound admitted native occupancy)

end BinaryJoltQed.Piop.Memory.Bytecode
