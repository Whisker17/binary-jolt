import BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Host.Coefficients
import BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Host.Composition
import BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Language

/-!
# Proofs about the mirror residuals of the bytecode chunks

## Main statements

* `bytecode_mirror_degree_le`: proof of `BytecodeMirrorDegreeLe`.
* `bytecode_mirror_complete`: proof of `BytecodeMirrorComplete`.
* `bytecode_mirror_round_by_round_sound`: proof of `BytecodeMirrorRoundByRoundSound`.
* `bytecode_mirror_knowledge_sound`: proof of `BytecodeMirrorKnowledgeSound`, from round-by-round
  soundness.
-/

namespace BinaryJoltQed.Piop.Memory.Bytecode

open Interactive Interaction OracleComp MvPolynomial Sumcheck
open CPoly (CMvPolynomial)
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages.Memory.Bytecode (haltCheck)
open HostComposition
open scoped ENNReal NNReal Interactive.Choreo.ProtocolNotation

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

/-- The mirror residuals at $r_3$ have degree at most two in each digit coordinate. -/
theorem bytecode_mirror_degree_le : BytecodeMirrorDegreeLe := by
  intro admitted bits c r₃ h
  unfold mirrorResidualAtCycle OneHotMirror.batchedResidual
  simp only [map_sum, _root_.map_mul, aeval_rename, Sum.elim_comp_inl, Sum.elim_comp_inr,
    aeval_X_left_apply, show (fun i => C (σ := Fin ((Layout.constraintChunks admitted.widths)[c]).2)
      (r₃ i)) = C ∘ r₃ from rfl, aeval_C_comp_left]
  refine (degreeOf_sum_le _ _ _).trans (Finset.sup_le fun j _ => ?_)
  apply (MvPolynomial.degreeOf_mul_le _ _ _).trans
  rw [degreeOf_C, zero_add]
  exact OneHotMirror.degreeOf_mirrorResidual_le _ _

variable {admitted : Admitted}

/-- Evaluation on the address slice completes the specialization at the cycle point. -/
private theorem eval_slice (bits : BitTable admitted)
    (c : Fin (Layout.constraintChunks admitted.widths).length) (r₃ : Fin admitted.logT → F128)
    (a : Fin admitted.logKBytecode → F128) :
    mirrorResidualAt admitted bits c r₃ a =
      eval (fun h => addressCoordinate a (chunkOffset admitted.widths c + h.val))
        (mirrorResidualAtCycle admitted bits c r₃) := by
  unfold mirrorResidualAt mirrorResidualAtCycle
  rw [← aeval_eq_eval, ← aeval_eq_eval, comp_aeval_apply]
  congr 2
  funext i
  cases i <;> simp

/-- The read-address identity specialized to one coefficient vector. -/
private def DrawHolds (record : InputStatement admitted) (bits : BitTable admitted)
    (γ : Fin 17 → F128) : Prop :=
  inputClaim admitted record γ =
    ∑ k, ∑ t, (summandFactors admitted record.points γ 1 bits t).1 k *
      (summandFactors admitted record.points γ 1 bits t).2 k

/-- At a Boolean vertex the unrestricted product factors read the indexed row. -/
private theorem table_vertex {n : ℕ} (t : Fin (2 ^ n) → F128) (v : Fin n → Fin 2) :
    (Spartan.restrictTable t [] n (Nat.zero_add _)).eval ((![0, 1] : Fin 2 → F128) ∘ v) =
      t (finFunctionFinEquiv v) := by
  have hgrid : (![0, 1] : Fin 2 → F128) ∘ v = fun i => ((v i : ℕ) : F128) := by
    funext i
    rw [Function.comp_apply]
    generalize v i = b
    fin_cases b <;> simp
  rw [hgrid, Spartan.eval_restrictTable_boolean, Spartan.columnPoint_nil,
    CompPoly.CMlPolynomialEval.eval_ofFn_boolean]

variable (record : InputStatement admitted) (bits : BitTable admitted)
  (γ : Fin 17 → F128) (β : F128)

/-- The initial Sum-check claim is precisely the row identity multiplied by the batch weight. -/
private theorem initial_iff :
    ((β * inputClaim admitted record γ, initialCoordinates admitted), bits) ∈
        (addressSummand admitted record.points γ β).language ![0, 1] admitted.logKBytecode ↔
      β = 0 ∨ DrawHolds record bits γ := by
  refine ((addressSummand admitted record.points γ β).mem_language ![0, 1]
    (β * inputClaim admitted record γ) (initialCoordinates admitted) bits).trans ?_
  change (∑ v : Fin admitted.logKBytecode → Fin 2,
    (productPolynomial admitted (summandFactors admitted record.points γ β bits)
      (initialCoordinates admitted)).eval ((![0, 1] : Fin 2 → F128) ∘ v)) = _ ↔ _
  unfold DrawHolds
  rw [or_comm, ← mul_eq_mul_left_iff, eq_comm]
  rw [← Equiv.sum_comp finFunctionFinEquiv, Finset.mul_sum]
  refine iff_of_eq (congrArg (β * inputClaim admitted record γ = ·) ?_)
  refine Finset.sum_congr rfl fun v _ => ?_
  rw [productPolynomial, CMvPolynomial.eval_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [CMvPolynomial.eval_mul, initialCoordinates, table_vertex, table_vertex]
  cases t <;> simp [summandFactors, mul_assoc]

/-- The prover reports the address opening and the verifier checks the terminal equation. -/
private noncomputable def reportClaim (points : Points admitted) (γ : Fin 17 → F128) (β : F128) :
    Choreo.OracleScript (F128 × AddressCoordinates admitted 0) (bitsOracle admitted)
      (OutputStatement admitted) (bitsOracle admitted) addressClaimProtocolSpec Unit Unit :=
  protocol
    input (c, a), oracles bits
    prover sends z : F128 := addressClaimAt admitted points γ (addressPoint a) bits
    verifier checks "bytecode read address" :
      c = terminalValue admitted γ β z (addressPoint a)
    output ⟨points, γ, addressPoint a, z⟩, oracles bits

/-- The rounds and final message after both coefficient draws. -/
private noncomputable def afterScale :
    Stage (bitsOracle admitted) (OutputStatement admitted)
      (PFunctor.FreeM.append (quadraticCodec.sumcheckProtocolSpec admitted.logKBytecode)
        fun _ => addressClaimProtocolSpec) :=
  ((addressSummand admitted record.points γ β).sumcheckWith ![0, 1] quadraticCodec
    admitted.logKBytecode Unit (β * inputClaim admitted record γ, initialCoordinates admitted)).bind
      (reportClaim record.points γ β)

/-- An honest report satisfies the terminal check and evaluates each zero residual to zero. -/
private theorem report_complete (c : F128) (a : AddressCoordinates admitted 0)
    (hc : ((c, a), bits) ∈ (addressSummand admitted record.points γ β).language ![0, 1] 0)
    (hm : BytecodeMirrorsVanish admitted bits record.points.r₃) :
    HonestAt (reportClaim record.points γ β (c, a)) bits
      (fun out d => (out, d) ∈ mirrorOutputLanguage admitted) := by
  intro obs hobs
  have heq := ((terminal_claim_iff admitted record.points γ β c a bits).mp hc).symm
  simp only [reportClaim, Choreo.withInputOracles, Choreo.jointRunAux_send,
    Choreo.liftUnif_pure, pure_bind, Choreo.jointRunAux_finish,
    simulateQ_pure, mem_support_pure_iff] at hobs
  subst obs
  refine ⟨?_, rfl, ?_⟩
  · simp [OracleMap.weaken, Choreo.PrefixOf.map, OracleMap.comp, OracleMap.id, heq]
  · intro c hc
    change mirrorResidualAt admitted bits c record.points.r₃ (addressPoint a) = 0
    rw [eval_slice, hm c hc, _root_.map_zero]

/-- Perfect Sum-check completeness carries the vanishing polynomials on the unchanged table. -/
private theorem afterScale_complete (hid : DrawHolds record bits γ)
    (hmir : BytecodeMirrorsVanish admitted bits record.points.r₃) :
    HonestAt (afterScale record γ β) bits
      (fun out d => (out, d) ∈ mirrorOutputLanguage admitted) := by
  let S := addressSummand admitted record.points γ β
  let inv : (k : ℕ) → S.Stmt k → (S.Oracle k).Data → Unit → Prop :=
    fun _ _ d _ => BytecodeMirrorsVanish admitted d record.points.r₃
  have hlaw : quadraticCodec.Lawful (Rule.grid ![0, 1]) :=
    (Codec.omitCoeff_lawful_iff _ _).mpr (Rule.coeffWeight_boolean_of_ne_zero (by decide))
  have hrounds := S.sumcheckWith_perfectlyComplete ![0, 1] quadraticCodec hlaw
    admitted.logKBytecode inv (fun _ _ _ _ => id)
  unfold afterScale
  refine honest_bind (mid := fun x d => ((x, d), ()) ∈ S.relation ![0, 1] inv 0) ?_ ?_
  · exact hrounds ((β * inputClaim admitted record γ, initialCoordinates admitted), bits) ()
      ⟨(initial_iff record bits γ β).mpr (.inr hid), hmir⟩
  · rintro ⟨c, a⟩ d ⟨hc, hm⟩
    exact report_complete record d γ β c a hc hm

/-- Batch `memory.bytecode` is complete with error 0 for the languages strengthened by the
mirror residuals. -/
theorem bytecode_mirror_complete : BytecodeMirrorComplete := by
  intro admitted oracle
  refine Choreo.oracleReduction_completeness_of_jointRun _ _ _ ?_ oracle
  rintro ⟨record, bits⟩ ⟨⟩ ⟨hin, hmir⟩ obs hobs
  obtain ⟨hh, hid⟩ := (inputLanguage_iff_identity admitted record bits).mp hin
  change obs ∈ support ((Choreo.check "final row halts" (decide (haltCheck admitted = true))
    (Choreo.challenge _ fun γ => Choreo.challenge _ fun β => afterScale record γ β))
      |>.jointRunAux () bits true) at hobs
  simp only [Choreo.jointRunAux_check, hh, decide_true, Bool.and_true,
    Choreo.jointRunAux_challenge, mem_support_bind_iff,
    Choreo.support_simulateQ_liftChalChallenge, mem_support_pure_iff] at hobs
  obtain ⟨γ, _, _, ⟨β, _, o, ho, rfl⟩, rfl⟩ := hobs
  exact afterScale_complete record bits γ β (hid γ) hmir o ho

/-- In the base configuration the public folds interpolate their original rows. -/
private theorem base_fold (points : Points admitted) (γ : Fin 17 → F128)
    (e : Tables.BytecodeGroup) :
    configuredFoldTable admitted (.base admitted) .base points γ e =
      foldTable admitted points γ e := by
  funext k
  have hvertex (t : Fin (2 ^ admitted.logKBytecode) → F128) :
      EvalContext.mleAt (Protocol.bits k) t = t k := by simp [EvalContext.mleAt, eq_bits]
  unfold foldTable EvalContext.bytecodeFolds
  erw [hvertex]
  cases e <;> try rfl
  have hzero : routerAddedTable (.base admitted) .base γ k = 0 := by
    change (0 : F128) * _ + 0 * _ = 0
    simp
  simp only [configuredFoldTable, hzero, add_zero]
  rfl

/-- The configured hyperplane test at empty occupancy is exactly the native identity. -/
private theorem base_draw_iff :
    configuredInputClaim admitted (.base admitted) .base ⟨record, (), ()⟩ γ =
        configuredRowSum (.base admitted) .base ⟨record, (), ()⟩ bits γ ↔
      DrawHolds record bits γ := by
  have hclaim : configuredInputClaim admitted (.base admitted) .base ⟨record, (), ()⟩ γ =
      inputClaim admitted record γ := by
    change inputClaim admitted record γ + 0 * 0 + 0 * 0 = _
    simp
  have hfactors : configuredFactors admitted (.base admitted) .base record.points γ 1 bits =
      summandFactors admitted record.points γ 1 bits := by
    funext t
    cases t with
    | none => rfl
    | some e => simp only [configuredFactors, base_fold, summandFactors]
  rw [hclaim]
  simp only [configuredRowSum, hfactors, DrawHolds]

/-- A false identity survives the coefficient draw only on a hyperplane. -/
private theorem draw_sound :
    SoundAt (p := coefficientProtocolSpec) (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹)
      ((record, bits) ∈ mirrorInputLanguage admitted)
      (fun tr => haltCheck admitted = true ∧ DrawHolds record bits tr.1 ∧
        BytecodeMirrorsVanish admitted bits record.points.r₃) := by
  let next := fun γ => haltCheck admitted = true ∧ DrawHolds record bits γ ∧
    BytecodeMirrorsVanish admitted bits record.points.r₃
  refine RBRSoundnessTree.toRbrSoundnessUsing _ _ _ _ _ fun _ hn =>
    .oracleChallenge next (fun _ => ?_) fun _ => .done fun h => h
  by_cases hid : ReadAddressIdentity admitted record bits
  · refine le_of_eq_of_le (prEvent_eq_zero_of_forall_not _ _ ?_) zero_le
    rintro _ ⟨hh, _, hm⟩
    exact hn ⟨(inputLanguage_iff_identity admitted record bits).mpr ⟨hh, hid⟩, hm⟩
  · have herror := coefficient_error (.base admitted) .base ⟨record, (), ()⟩ bits
      (fun h => hid fun γ => (base_draw_iff record bits γ).mp (h γ))
    exact le_trans (prEvent_mono _ _ _ fun γ h => (base_draw_iff record bits γ).mpr h.2.1)
      herror

/-- Only a zero weight can erase a failure before the address rounds. -/
private theorem scale_sound :
    SoundAt (p := scaleProtocolSpec F128) (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹)
      (DrawHolds record bits γ ∧ BytecodeMirrorsVanish admitted bits record.points.r₃)
      (fun tr => tr.1 = (0 : F128) ∨ DrawHolds record bits γ ∧
        BytecodeMirrorsVanish admitted bits record.points.r₃) := by
  refine RBRSoundnessTree.toRbrSoundnessUsing _ _ _ _ _ fun _ hn =>
    .oracleChallenge (fun b : F128 => b = 0)
      (fun _ => (SampleableType.prEvent_uniformSample_eq_singleton (0 : F128)).le)
      fun _ => .done fun hb h => hn (h.resolve_left hb)

section SharedDraw

variable {F : Type} [Field F] [DecidableEq F] [Fintype F] [SampleableType F]
  {degree n : ℕ} (codec : Codec F degree)

/-- Restricting a nonzero polynomial to zero costs at most the round's degree bound. -/
private theorem restrict_sound (p : MvPolynomial (Fin (n + 1)) F) (hd : p.degreeOf 0 ≤ degree) :
    SoundAt (p := codec.roundProtocolSpec)
      (fun _ => (((degree : ℝ≥0) / Fintype.card F : ℝ≥0) : ℝ≥0∞))
      (p = 0) (fun tr => Polynomial.eval (C (show F from tr.2.1)) (finSuccEquiv F n p) = 0) := by
  classical
  refine RBRSoundnessTree.toRbrSoundnessUsing _ _ _ _ _ fun _ hn => .messageKeep fun _ =>
    .oracleChallenge (fun r : F => Polynomial.eval (C r) (finSuccEquiv F n p) = 0)
      (fun _ => ?_) fun _ => .done fun h => h
  change Pr{let r ← $ᵗ F}[Polynomial.eval (C r) (finSuccEquiv F n p) = 0] ≤
    (((degree : ℝ≥0) / Fintype.card F : ℝ≥0) : ℝ≥0∞)
  rw [ENNReal.coe_div (by exact_mod_cast Fintype.card_ne_zero), ENNReal.coe_natCast,
    ENNReal.coe_natCast, SampleableType.prEvent_uniformSample_le_div_iff]
  by_contra! hcard
  exact hn (eq_zero_of_degreeOf_zero_lt_card_of_eval_C_eq_zero _ (hd.trans_lt hcard)
    fun _ hx => (Finset.mem_filter.mp hx).2)

/-- The decoded Sum-check challenges test a polynomial at the codec's existing round errors. -/
private theorem polynomial_sound {d : ℕ} (grid : Fin d → F) (target : F)
    (p : MvPolynomial (Fin n) F) (hd : ∀ i, p.degreeOf i ≤ degree) :
    SoundAt (codec.sumcheckRbrError n) (p = 0)
      (fun tr => eval (sumcheckChallenges F degree n
        (codec.decodeTranscript grid n target tr)) p = 0) := by
  induction n generalizing target with
  | zero =>
    refine SoundAt.direct fun tr h => ?_
    rw [p.eq_C_of_isEmpty, eval_C] at h
    rw [p.eq_C_of_isEmpty, h, map_zero]
  | succ n ih =>
    refine (restrict_sound codec p (hd 0)).append (f := codec.sumcheckRbrError n) ?_
    rintro ⟨msg, r, _⟩
    let next := Impl.Representation.evaluate F degree (codec.decode (Rule.grid grid) target msg) r
    have htail := ih next (Polynomial.eval (C r) (finSuccEquiv F n p))
      (fun i => (degreeOf_eval_C_finSuccEquiv p i r).trans (hd i.succ))
    refine htail.mono id fun tr h => ?_
    rw [eval_comp_eval_C_finSuccEquiv]
    exact h

end SharedDraw

/-- A covered chunk lies wholly within the prefix of bytecode digits. -/
private theorem slice_bound {w : Layout.ChunkWidths}
    (c : Fin (Layout.constraintChunks w).length) (hc : MirroredBytecodeChunk w c) :
    chunkOffset w c + ((Layout.constraintChunks w)[c]).2 ≤ w.bytecode.sum := by
  have hlen : c.val < (Layout.bytecodeChunks w).length := by
    simpa [Layout.bytecodeChunks] using hc.1
  have hsum : ((Layout.bytecodeChunks w).map Prod.snd).sum = w.bytecode.sum := by
    simp [Layout.bytecodeChunks, Function.comp_def]
  have hprefix : (Layout.constraintChunks w).take (c.val + 1) =
      (Layout.bytecodeChunks w).take (c.val + 1) := by
    have hlen' : c.val + 1 ≤ (Layout.bytecodeChunks w ++ Layout.ramChunks w).length := by
      rw [List.length_append]
      omega
    exact (List.take_append_of_le_length hlen').trans (List.take_append_of_le_length hlen)
  rw [← hsum, ← List.take_append_drop (c.val + 1) (Layout.bytecodeChunks w),
    List.map_append, List.sum_append, ← hprefix, List.take_succ_eq_append_getElem c.isLt,
    List.map_append, List.sum_append, List.map_singleton, List.sum_singleton]
  exact Nat.le_add_right _ _

/-- A failed mirror gives a nonzero quadratic polynomial in the full address variables. -/
private theorem failed_mirror (r : Fin admitted.logT → F128)
    (h : ¬ BytecodeMirrorsVanish admitted bits r) :
    ∃ p : MvPolynomial (Fin admitted.logKBytecode) F128, p ≠ 0 ∧
      (∀ i, p.degreeOf i ≤ 2) ∧
      ∀ a, BytecodeMirrorsVanishAt admitted bits r a → eval a p = 0 := by
  classical
  unfold BytecodeMirrorsVanish at h
  push Not at h
  obtain ⟨c, hc, hne⟩ := h
  let offset := chunkOffset admitted.widths c
  let width := ((Layout.constraintChunks admitted.widths)[c]).2
  have hfits : offset + width ≤ admitted.logKBytecode := slice_bound c hc
  let index : Fin width → Fin admitted.logKBytecode := fun i => ⟨offset + i.val, by omega⟩
  have hinj : Function.Injective index := fun _ _ he =>
    Fin.ext (Nat.add_left_cancel (congrArg Fin.val he))
  let p := mirrorResidualAtCycle admitted bits c r
  refine ⟨rename index p, fun hz => hne (rename_eq_zero_of_injective hinj hz), ?_, ?_⟩
  · intro j
    by_cases hz : (rename index p).degreeOf j = 0
    · exact hz.le.trans (Nat.zero_le _)
    obtain ⟨i, _, rfl⟩ := mem_vars_rename index p (mem_vars_iff_degreeOf_ne_zero.mpr hz)
    rw [degreeOf_rename_of_injective hinj]
    exact bytecode_mirror_degree_le admitted bits c r i
  · intro a ha
    have he : a ∘ index = fun i => addressCoordinate a (offset + i.val) := by
      funext i
      rw [addressCoordinate, dite_eq_left (by omega)]
      rfl
    rw [eval_rename, he]
    exact (eval_slice bits c r a).symm.trans (ha c hc)

/-- The rounds append the address coordinates in order and preserve the oracle assignment. -/
private theorem fixed_address {n : ℕ} (r : Fin n → F128) (x : AddressCoordinates admitted n) :
    let S := addressSummand admitted record.points γ β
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
    let S := addressSummand admitted record.points γ β
    let n := admitted.logKBytecode
    let result := ((S.sumcheckWith ![0, 1] quadraticCodec n Unit
      (target, initialCoordinates admitted)).eval bits tr).2
    addressPoint result.1.2 =
      sumcheckChallenges F128 2 n (quadraticCodec.decodeTranscript ![0, 1] n target tr) ∧
      result.2 = bits := by
  let S := addressSummand admitted record.points γ β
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
      (((x, bits) ∈ (addressSummand admitted record.points γ β).language ![0, 1] 0) ∧
        BytecodeMirrorsVanishAt admitted bits record.points.r₃ (addressPoint x.2))
      (Valid (reportClaim record.points γ β x) bits
        (fun out d => (out, d) ∈ mirrorOutputLanguage admitted)) := by
  obtain ⟨c, a⟩ := x
  refine SoundAt.direct ?_
  rintro ⟨z, ⟨⟩⟩ h
  have hcheck : decide (c = terminalValue admitted γ β z (addressPoint a)) = true :=
    h.1 ⟨"bytecode read address", _⟩ (List.mem_cons_self ..)
  have hz : z = addressClaimAt admitted record.points γ (addressPoint a) bits := h.2.1
  refine ⟨(terminal_claim_iff admitted record.points γ β c a bits).mpr ?_, h.2.2⟩
  rw [← hz]
  exact (of_decide_eq_true hcheck).symm

/-- One failed condition suffices, so the same round errors cover both the sum and mirrors. -/
private theorem afterScale_sound :
    SoundAt (errors (quadraticCodec.sumcheckRbrError admitted.logKBytecode)
      (q := addressClaimProtocolSpec) (fun _ => 0))
      (β = 0 ∨ DrawHolds record bits γ ∧ BytecodeMirrorsVanish admitted bits record.points.r₃)
      (Valid (afterScale record γ β) bits
        (fun out d => (out, d) ∈ mirrorOutputLanguage admitted)) := by
  let S := addressSummand admitted record.points γ β
  let n := admitted.logKBytecode
  let target := β * inputClaim admitted record γ
  let x : F128 × S.Stmt n := (target, initialCoordinates admitted)
  unfold afterScale
  refine sound_bind (mid := fun y d => (y, d) ∈ S.language ![0, 1] 0 ∧
    BytecodeMirrorsVanishAt admitted d record.points.r₃ (addressPoint y.2)) ?_ ?_
  · by_cases hm : BytecodeMirrorsVanish admitted bits record.points.r₃
    · have hs := S.sumcheckWith_rbrSoundness ![0, 1] quadraticCodec n
      refine (soundAt_of_verifier hs x bits).mono ?_ fun _ h => ⟨h.1, h.2.1⟩
      intro hin
      exact ((initial_iff record bits γ β).mp hin).imp_right fun hid => ⟨hid, hm⟩
    · obtain ⟨p, hp, hd, heval⟩ := failed_mirror bits record.points.r₃ hm
      refine (polynomial_sound quadraticCodec ![0, 1] target p hd).mono
        (fun hz => (hp hz).elim) ?_
      intro tr h
      obtain ⟨ha, hb⟩ := rounds_output record bits γ β target tr
      have hmir := h.2.2
      erw [hb, ha] at hmir
      exact heval _ hmir
  · intro tr
    exact report_sound record _ γ β _

/-- Batch `memory.bytecode` is round-by-round sound for the languages strengthened by the mirror
residuals, with the errors of `bytecodeRoundError`. -/
theorem bytecode_mirror_round_by_round_sound : BytecodeMirrorRoundByRoundSound := by
  intro admitted
  refine verifier_of_soundAt ?_
  intro record bits
  let tailSpec := PFunctor.FreeM.append (quadraticCodec.sumcheckProtocolSpec admitted.logKBytecode)
    fun _ => addressClaimProtocolSpec
  let tailError := errors (quadraticCodec.sumcheckRbrError admitted.logKBytecode)
    (q := addressClaimProtocolSpec) (fun _ => 0)
  by_cases hh : haltCheck admitted = true
  · refine (draw_sound record bits).append
      (q := PFunctor.FreeM.append (scaleProtocolSpec F128) fun _ => tailSpec)
      (f := errors (p := scaleProtocolSpec F128) (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹)
        tailError) ?_
    rintro ⟨γ, ⟨⟩⟩
    refine ((scale_sound record bits γ).mono (fun h => ⟨hh, h⟩) (fun _ => id)).append
      (q := tailSpec) (f := tailError) ?_
    rintro ⟨β, ⟨⟩⟩
    refine (afterScale_sound record bits γ β).mono id ?_
    intro tr h
    exact ⟨fun _ hm => h.1 _ (List.mem_cons_of_mem _ hm), h.2⟩
  · refine SoundAt.direct fun tr h => ?_
    have hcheck : decide (haltCheck admitted = true) = true :=
      h.1 ⟨"final row halts", decide (haltCheck admitted = true)⟩ (List.mem_cons_self ..)
    exact (hh (of_decide_eq_true hcheck)).elim

/-- Batch `memory.bytecode` is round-by-round knowledge sound for the languages strengthened by
the mirror residuals. -/
theorem bytecode_mirror_knowledge_sound : BytecodeMirrorKnowledgeSound :=
  fun admitted =>
    Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing (bytecode_mirror_round_by_round_sound admitted)

end BinaryJoltQed.Piop.Memory.Bytecode
