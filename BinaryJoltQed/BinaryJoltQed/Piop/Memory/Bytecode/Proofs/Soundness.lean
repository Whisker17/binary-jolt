import BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Host.Coefficients
import BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Host.Composition
import BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Language

/-!
# Proofs of completeness and soundness of the bytecode read-address batch

## Main statements

* `bytecode_complete`: proof of `BytecodeComplete`.
* `bytecode_round_by_round_sound`: proof of `BytecodeRoundByRoundSound`.
* `bytecode_knowledge_sound`: proof of `BytecodeKnowledgeSound`, from round-by-round soundness.
-/

namespace BinaryJoltQed.Piop.Memory.Bytecode

open Interactive Interaction OracleComp Sumcheck
open CPoly (CMvPolynomial)
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages.Memory.Bytecode (haltCheck)
open HostComposition
open scoped ENNReal Interactive.Choreo.ProtocolNotation

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

variable {admitted : Admitted}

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

/-- The honest opening satisfies the terminal equation and the output language. -/
private theorem report_complete (c : F128) (a : AddressCoordinates admitted 0)
    (hc : ((c, a), bits) ∈ (addressSummand admitted record.points γ β).language ![0, 1] 0) :
    HonestAt (reportClaim record.points γ β (c, a)) bits
      (fun out d => (out, d) ∈ outputLanguage admitted) := by
  intro obs hobs
  have heq := ((terminal_claim_iff admitted record.points γ β c a bits).mp hc).symm
  simp only [reportClaim, Choreo.withInputOracles, Choreo.jointRunAux_send,
    Choreo.liftUnif_pure, pure_bind, Choreo.jointRunAux_finish,
    simulateQ_pure, mem_support_pure_iff] at hobs
  subst obs
  refine ⟨?_, rfl⟩
  simp [OracleMap.weaken, Choreo.PrefixOf.map, OracleMap.comp, OracleMap.id, heq]

/-- A true row identity gives an honest accepting run for every batch weight. -/
private theorem afterScale_complete (hid : DrawHolds record bits γ) :
    HonestAt (afterScale record γ β) bits
      (fun out d => (out, d) ∈ outputLanguage admitted) := by
  let S := addressSummand admitted record.points γ β
  let inv : (k : ℕ) → S.Stmt k → (S.Oracle k).Data → Unit → Prop := fun _ _ _ _ => True
  have hlaw : quadraticCodec.Lawful (Rule.grid ![0, 1]) :=
    (Codec.omitCoeff_lawful_iff _ _).mpr (Rule.coeffWeight_boolean_of_ne_zero (by decide))
  have hrounds := S.sumcheckWith_perfectlyComplete ![0, 1] quadraticCodec hlaw
    admitted.logKBytecode inv (fun _ _ _ _ => id)
  unfold afterScale
  refine honest_bind (mid := fun x d => ((x, d), ()) ∈ S.relation ![0, 1] inv 0) ?_ ?_
  · exact hrounds ((β * inputClaim admitted record γ, initialCoordinates admitted), bits) ()
      ⟨(initial_iff record bits γ β).mpr (.inr hid), trivial⟩
  · rintro ⟨c, a⟩ d ⟨hc, _⟩
    exact report_complete record d γ β c a hc

/-- Batch `memory.bytecode` is complete with error 0. -/
theorem bytecode_complete : BytecodeComplete := by
  intro admitted oracle
  refine Choreo.oracleReduction_completeness_of_jointRun _ _ _ ?_ oracle
  rintro ⟨record, bits⟩ ⟨⟩ hin obs hobs
  obtain ⟨hh, hid⟩ := (inputLanguage_iff_identity admitted record bits).mp hin
  change obs ∈ support ((Choreo.check "final row halts" (decide (haltCheck admitted = true))
    (Choreo.challenge _ fun γ => Choreo.challenge _ fun β => afterScale record γ β))
      |>.jointRunAux () bits true) at hobs
  simp only [Choreo.jointRunAux_check, hh, decide_true, Bool.and_true,
    Choreo.jointRunAux_challenge, mem_support_bind_iff,
    Choreo.support_simulateQ_liftChalChallenge, mem_support_pure_iff] at hobs
  obtain ⟨γ, _, _, ⟨β, _, o, ho, rfl⟩, rfl⟩ := hobs
  exact afterScale_complete record bits γ β (hid γ) o ho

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

/-- Once the halt check passes, a false input can pass the coefficient test only on a hyperplane. -/
private theorem draw_sound (hHalt : haltCheck admitted = true) :
    SoundAt (p := coefficientProtocolSpec) (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹)
      ((record, bits) ∈ inputLanguage admitted) (fun tr => DrawHolds record bits tr.1) := by
  refine RBRSoundnessTree.toRbrSoundnessUsing _ _ _ _ _ fun _ hFalse =>
    .oracleChallenge (DrawHolds record bits) (fun _ => ?_) fun _ => .done fun h => h
  have hFailure : ¬ ReadAddressIdentity admitted record bits :=
    fun h => hFalse ((inputLanguage_iff_identity admitted record bits).mpr ⟨hHalt, h⟩)
  have hError := coefficient_error (.base admitted) .base ⟨record, (), ()⟩ bits
    (fun h => hFailure fun γ => (base_draw_iff record bits γ).mp (h γ))
  exact le_trans (prEvent_mono _ _ _ fun γ h => (base_draw_iff record bits γ).mpr h) hError

/-- Only a zero batch weight can turn a false row identity into a true initial claim. -/
private theorem scale_sound :
    SoundAt (p := scaleProtocolSpec F128) (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹)
      (DrawHolds record bits γ) (fun tr => tr.1 = (0 : F128) ∨ DrawHolds record bits γ) := by
  refine RBRSoundnessTree.toRbrSoundnessUsing _ _ _ _ _ fun _ hFalse =>
    .oracleChallenge (fun b : F128 => b = 0)
      (fun _ => (SampleableType.prEvent_uniformSample_eq_singleton (0 : F128)).le)
      fun _ => .done fun hb h => hFalse (h.resolve_left hb)

/-- A true output opening and a passing terminal check imply the final Sum-check claim. -/
private theorem report_sound (x : F128 × AddressCoordinates admitted 0) :
    SoundAt (p := addressClaimProtocolSpec) (fun _ => 0)
      ((x, bits) ∈ (addressSummand admitted record.points γ β).language ![0, 1] 0)
      (Valid (reportClaim record.points γ β x) bits
        (fun out d => (out, d) ∈ outputLanguage admitted)) := by
  obtain ⟨c, a⟩ := x
  refine SoundAt.direct ?_
  rintro ⟨z, ⟨⟩⟩ h
  have hcheck : decide (c = terminalValue admitted γ β z (addressPoint a)) = true :=
    h.1 ⟨"bytecode read address", _⟩ (List.mem_cons_self ..)
  have hz : z = addressClaimAt admitted record.points γ (addressPoint a) bits := h.2
  apply (terminal_claim_iff admitted record.points γ β c a bits).mpr
  rw [← hz]
  exact (of_decide_eq_true hcheck).symm

/-- The final message adds no error to the quadratic Sum-check rounds. -/
private theorem afterScale_sound :
    SoundAt (errors (quadraticCodec.sumcheckRbrError admitted.logKBytecode)
      (q := addressClaimProtocolSpec) (fun _ => 0))
      (β = 0 ∨ DrawHolds record bits γ)
      (Valid (afterScale record γ β) bits (fun out d => (out, d) ∈ outputLanguage admitted)) := by
  let S := addressSummand admitted record.points γ β
  let x := (β * inputClaim admitted record γ, initialCoordinates admitted)
  have hRounds := S.sumcheckWith_rbrSoundness ![0, 1] quadraticCodec admitted.logKBytecode
  unfold afterScale
  refine sound_bind (mid := fun y d => (y, d) ∈ S.language ![0, 1] 0) ?_ ?_
  · exact (soundAt_of_verifier hRounds x bits).mono (initial_iff record bits γ β).mp (fun _ => id)
  · intro tr
    exact report_sound record _ γ β _

/-- Batch `memory.bytecode` is round-by-round sound, with the error of each challenge given by
`bytecodeRoundError`. -/
theorem bytecode_round_by_round_sound : BytecodeRoundByRoundSound := by
  intro admitted
  refine verifier_of_soundAt ?_
  intro record bits
  let tailSpec := PFunctor.FreeM.append (quadraticCodec.sumcheckProtocolSpec admitted.logKBytecode)
    fun _ => addressClaimProtocolSpec
  let tailError := errors (quadraticCodec.sumcheckRbrError admitted.logKBytecode)
    (q := addressClaimProtocolSpec) (fun _ => 0)
  by_cases hh : haltCheck admitted = true
  · refine (draw_sound record bits hh).append
      (q := PFunctor.FreeM.append (scaleProtocolSpec F128) fun _ => tailSpec)
      (f := errors (p := scaleProtocolSpec F128) (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹)
        tailError) ?_
    rintro ⟨γ, ⟨⟩⟩
    refine (scale_sound record bits γ).append
      (q := tailSpec) (f := tailError) ?_
    rintro ⟨β, ⟨⟩⟩
    refine (afterScale_sound record bits γ β).mono id ?_
    intro tr h
    exact ⟨fun _ hm => h.1 _ (List.mem_cons_of_mem _ hm), h.2⟩
  · refine SoundAt.direct fun tr h => ?_
    have hcheck : decide (haltCheck admitted = true) = true :=
      h.1 ⟨"final row halts", decide (haltCheck admitted = true)⟩ (List.mem_cons_self ..)
    exact (hh (of_decide_eq_true hcheck)).elim

/-- Batch `memory.bytecode` is round-by-round knowledge sound with an empty auxiliary witness. -/
theorem bytecode_knowledge_sound : BytecodeKnowledgeSound :=
  fun admitted =>
    Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing (bytecode_round_by_round_sound admitted)

end BinaryJoltQed.Piop.Memory.Bytecode
