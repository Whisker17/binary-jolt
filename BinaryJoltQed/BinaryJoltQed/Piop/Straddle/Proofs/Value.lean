import BinaryJoltQed.Exec.StateOpenings
import BinaryJoltQed.Piop.Straddle.Proofs.Read
import BinaryJoltQed.Verifier.Stages.Memory.Words

/-!
# The port-aware RAM value check

The history weight interpolates the strict prefix of writes at the read point. The
protection correction applies only to the read claim. The verifier folds that claim
and the final RAM claim before the quartic Sum-check.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Straddle

open scoped ENNReal NNReal Interactive.Choreo.ProtocolNotation
open CPoly (CMvPolynomial)
open CompPoly Interactive Interaction OracleComp Sumcheck
open BinaryJoltQed.Rv64i BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Stages
open BinaryJoltQed.Verifier.Sumcheck (CompressedRound)

attribute [local instance] fieldComparison lawfulFieldComparison

open private lift_bitvec_xor from BinaryJoltQed.Piop.Straddle.Proofs.Link
open private initial_entry sum_read_cube no_writer xor_odd draw_error
  from BinaryJoltQed.Piop.Straddle.Proofs.Protection
open private table_sum table_eq split_basis table_ports from BinaryJoltQed.Piop.Straddle.Proofs.Read
open private bits_finFunctionFinEquiv eq_symm
  from BinaryJoltQed.Protocol.Correspondence.SpartanOuter
open private lt_eq_sum_sum from BinaryJoltQed.Protocol.Tables.Succinct

/-- The low-first expansion of the comparison polynomial separates the two points. -/
private theorem lt_expansion {n : ℕ} (x y : Fin n → F128) :
    Protocol.lt x y = ∑ i, ∑ j, Protocol.eq x (bits i) * Protocol.eq y (bits j) *
      (if i < j then 1 else 0) := by
  rw [lt_eq_sum_sum, ← finFunctionFinEquiv.sum_comp]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← finFunctionFinEquiv.sum_comp]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [bits_finFunctionFinEquiv, bits_finFunctionFinEquiv, eq_symm x, eq_symm y,
    eq_eq_eqTilde, eq_eq_eqTilde]

/-- With the first argument Boolean, comparison sums the weights of all later cycles. -/
private theorem lt_tail {n : ℕ} (i : Fin (2 ^ n)) (y : Fin n → F128) :
    Protocol.lt (bits i) y = ∑ j, Protocol.eq y (bits j) * (if i < j then 1 else 0) := by
  rw [lt_expansion, Finset.sum_eq_single i]
  · simp only [eq_bits, ite_true, one_mul]
  · intro k _ h
    simp [eq_bits, Ne.symm h]
  · simp

/-- Interpolation at the final point preserves the affine history weight. -/
private theorem history_weight {n : ℕ} (ch : ValueChallenges n) (x : Fin n → F128) :
    tableValue (historyWeightTable ch) x =
      ch.valueCoefficient * Protocol.lt x ch.readCycle + ch.finalCoefficient := by
  have one : ∑ i, Protocol.eq x (bits i) = 1 := by
    simpa only [EvalContext.mleAt, mul_one] using Exec.mleAt_one x
  rw [table_sum, lt_expansion]
  unfold historyWeightTable
  simp only [lt_tail, mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, one, one_mul]
  simp only [Finset.mul_sum]
  exact congrArg (· + ch.finalCoefficient) (Finset.sum_congr rfl fun _ _ =>
    Finset.sum_congr rfl fun _ _ => by ring)

/-- At the terminal point the three products use the actual column openings. -/
theorem portAwareValue_terminal_claim_iff : PortAwareValueTerminalClaimIff := by
  intro n writers ch claimed point tables
  have correction : tableValue (protectionCorrectionTable ch) point.point =
      ch.valueCoefficient * ch.protectionWeight * Protocol.eq ch.readCycle point.point := by
    rw [← table_eq ch.readCycle point.point, table_sum, table_sum, Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _
  have writes := table_ports (fun w => tables (.portWa w)) point.point
  erw [Summand.mem_language_zero]
  change (valueResidual ch tables point).eval Fin.elim0 = _ ↔ _
  simp only [valueResidual, restricted, CMvPolynomial.eval_add, CMvPolynomial.eval_mul,
    Spartan.eval_restrictTable_zero]
  change tableValue (historyWeightTable ch) point.point * tableValue (tables .ramRa) point.point *
    tableValue (tables .store) point.point * tableValue (tables .inc) point.point +
    tableValue (historyWeightTable ch) point.point * tableValue (valueWritesTable tables) point.point +
    tableValue (protectionCorrectionTable ch) point.point * tableValue (tables .store) point.point *
      tableValue (tables .inc) point.point = claimed ↔ _
  unfold valueWritesTable
  rw [history_weight, correction, writes]
  rfl

/-! ## Quartic Sum-check and the opening message -/

/-- The final message reports the columns at the fixed point and checks the remaining sum. -/
private def reportValue (n writers : ℕ) (ch : ValueChallenges n) :
    Choreo.OracleScript (F128 × FixedPoint n 0)
      (columnOracle (ValueColumn writers) n)
      (FixedPoint n 0 × ValueOpenings writers)
      (columnOracle (ValueColumn writers) n)
      (openingsProtocolSpec (ValueOpenings writers)) Unit Unit :=
  protocol
    input (s, r), oracles tables
    prover sends openings : ValueOpenings writers :=
      valueOpeningsAt r tables
    verifier checks "port-aware value" : s = valueTerminal ch r.point openings
    output (r, openings), oracles tables

/-- Honest quartic rounds end with a true terminal claim, for every challenge oracle. -/
theorem portAwareValue_complete : PortAwareValueComplete := by
  intro n writers ch oracle
  have lawful : quarticCodec.Lawful (Rule.grid ![0, 1]) :=
    (Codec.omitCoeff_lawful_iff _ _).mpr (Rule.coeffWeight_boolean_of_ne_zero one_ne_zero)
  have rounds := (valueSummand n writers ch).sumcheckWith_perfectlyComplete ![0, 1]
    quarticCodec lawful n (W := Unit) ⊤ Summand.IsFixInvariant.top
  rw [Summand.relation_top, Summand.relation_top] at rounds
  refine Choreo.PerfectlyComplete.completeness
    (Choreo.PerfectlyComplete.bind (s₂ := reportValue n writers ch) rounds ?_) oracle
  rintro ⟨⟨sum, point⟩, tables⟩ w hClaim obs hObs
  have hTrue := ((portAwareValue_terminal_claim_iff n writers ch sum point tables).mp hClaim).symm
  simp only [Choreo.jointRun, reportValue, Choreo.withInputOracles] at hObs
  rw [Choreo.jointRunAux_send, Choreo.liftUnif_pure, pure_bind] at hObs
  simp only [Choreo.jointRunAux_finish, simulateQ_pure, support_bind, support_pure,
    Set.mem_iUnion, Set.mem_singleton_iff, exists_prop, exists_eq_left] at hObs
  subst obs
  refine ⟨?_, rfl⟩
  simp only [Choreo.VerifierComp.eval_monadBind, Choreo.VerifierComp.eval_check,
    Choreo.VerifierComp.eval_monadPure, List.append_nil, List.all_cons, List.all_nil,
    Bool.and_true, Bool.true_and]
  exact ite_eq_left (decide_eq_true hTrue)

/-- True openings passing the final check imply the last sum, so only the rounds cost error. -/
theorem portAwareValue_round_by_round_sound : PortAwareValueRoundByRoundSound := by
  intro n writers ch
  have report : (Choreo.oracleVerifier (reportValue n writers ch)).rbrSoundnessUsing
      ((valueSummand n writers ch).language ![0, 1] 0) (valueOutputLanguage n writers)
      ⟨Choreo.uniformDraw (openingsProtocolSpec (ValueOpenings writers))⟩
      (fun _ => 0) := by
    refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _
      fun ⟨⟨sum, point⟩, tables⟩ hFalse => ?_
    refine .messageKeep fun openings => .done fun _ hAccept => hFalse ?_
    have verified := (Choreo.oracleVerifier_validAcceptance_iff (reportValue n writers ch)
      (sum, point) tables ⟨openings, ⟨⟩⟩ (valueOutputLanguage n writers)).mp hAccept
    apply (portAwareValue_terminal_claim_iff n writers ch sum point tables).mpr
    rw [← show openings = valueOpeningsAt point tables from verified.2]
    exact (of_decide_eq_true (verified.1 _ List.mem_cons_self)).symm
  have composed := Choreo.rbrSoundnessUsing_bind
    ((valueSummand n writers ch).sumcheckWith ![0, 1] quarticCodec n Unit) (reportValue n writers ch)
    ((valueSummand n writers ch).sumcheckWith_rbrSoundness ![0, 1] quarticCodec n) report
  refine (Choreo.rbrSoundness_iff_uniformDraw _ _ _ _).2 ?_
  simp only [portAwareValueProtocolSpec, Choreo.uniformDraw_append]
  exact composed

/-- The value columns already form the witness carried by the protocol. -/
theorem portAwareValue_knowledge_sound : PortAwareValueKnowledgeSound := by
  exact fun n writers ch => Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (portAwareValue_round_by_round_sound n writers ch)

/-- Each cycle coordinate costs one quartic round. -/
theorem portAwareValue_path_error_le : PortAwareValuePathErrorLe := by
  intro n writers path
  simp only [portAwareValueRoundError, portAwareValueProtocolSpec, sum_challengeNodesOn_combineDraw,
    Finset.sum_const_zero, add_zero]
  refine (quarticCodec.sum_challengeNodesOn_sumcheckRbrError_le n _).trans_eq ?_
  simp only [ENNReal.coe_div (by simp : (Fintype.card F128 : ℝ≥0) ≠ 0), ENNReal.coe_natCast]
  rw [show Fintype.card F128 = 2 ^ 128 from field_card_eq_two_pow_128,
    Nat.cast_pow, Nat.cast_ofNat, ← mul_div_assoc, mul_comm, Nat.cast_ofNat]

/-- The executable comparison and equality kernels give the terminal weights. -/
private theorem value_expected {n writers : ℕ} (ch : ValueChallenges n)
    (x : Fin n → F128) (openings : ValueOpenings writers) :
    portAwareValueExpected ch x openings = valueTerminal ch x openings := by
  simp only [portAwareValueExpected, valueTerminal, Exec.eqPts_ofFn, Exec.ltFast_eq]
  ring

/-- On arbitrary reports, the only check after the rounds is the Rust value equation. -/
theorem portAwareValue_final_check_matches_rust : PortAwareValueFinalCheckMatchesRust := by
  intro n writers ch statement tables rounds openings
  have hEval := Choreo.eval_bind
    ((valueSummand n writers ch).sumcheckWith ![0, 1] quarticCodec n Unit statement)
    (reportValue n writers ch) tables rounds ⟨openings, ⟨⟩⟩
  dsimp only
  erw [hEval]
  refine ⟨?_, rfl⟩
  rw [List.forall_mem_append, value_expected]
  refine and_congr_right fun _ => ?_
  exact ⟨fun h => of_decide_eq_true (h _ List.mem_cons_self), fun h check hMem => by
    obtain rfl := List.mem_singleton.mp hMem
    exact decide_eq_true h⟩

/-! ## Executable replay -/

open private decompress_eq_decode evaluate_coefficients from BinaryJoltQed.Piop.CubicRounds

/-- Compressed rounds follow the executable claim chain, appending challenges in draw order. -/
private theorem value_rounds {n k : ℕ} (writers : ℕ) (ch : ValueChallenges n)
    (fixed : FixedPoint n k) (tables : ValueColumn writers → Fin (2 ^ n) → F128)
    (messages : Fin k → CompressedRound 4) (challenges : Fin k → F128)
    (claims : Fin (k + 1) → F128)
    (hStep : ∀ i : Fin k, claims i.succ =
      Verifier.Sumcheck.eval (Verifier.Sumcheck.decompress (claims i.castSucc) (messages i))
        (challenges i)) :
    let evaluation := ((valueSummand n writers ch).sumcheckWith ![0, 1] quarticCodec k Unit
      (claims 0, fixed)).eval tables (compressedRoundTranscript k messages challenges)
    (∀ check ∈ evaluation.1, check.holds = true) ∧
      evaluation.2 = ((claims (Fin.last k),
        (⟨fixed.val ++ List.ofFn challenges, by simp [fixed.property]⟩ : FixedPoint n 0)), tables) := by
  induction k with
  | zero =>
    simp only [List.ofFn_zero, List.append_nil]
    exact ⟨fun _ h => (nomatch h), rfl⟩
  | succ k ih =>
    let S := valueSummand n writers ch
    let first : OracleTranscript quarticCodec.roundProtocolSpec :=
      ⟨(fun i => (messages 0).coeffs[i]), challenges 0, ⟨⟩⟩
    let round := S.roundWith ![0, 1] quarticCodec k Unit (claims 0, fixed)
    have hDetermines : quarticCodec.Determines (Rule.grid ![0, 1]) :=
      (Codec.omitCoeff_determines_iff _ _).mpr (Rule.coeffWeight_boolean_of_ne_zero one_ne_zero)
    have hFirst : ∃ checks : List Choreo.VerifierCheck,
        round.eval tables first = (checks, (Fin.tail claims 0, fixed.append (challenges 0)), tables) ∧
        ∀ check ∈ checks, check.holds = true := by
      refine ⟨_, Prod.ext (S.check_roundWith_of_determines ![0, 1] quarticCodec
        hDetermines k Unit (claims 0) fixed tables
        (fun i => (messages 0).coeffs[i]) (challenges 0)) ?_, ?_⟩
      · unfold round first
        erw [Summand.eval_roundWith, Summand.eval_round,
          ← decompress_eq_decode (claims 0) (messages 0), evaluate_coefficients]
        exact congrArg (fun next => ((next, fixed.append (challenges 0)), tables)) (hStep 0).symm
      · intro check hMember
        obtain rfl := List.mem_singleton.mp hMember
        rfl
    obtain ⟨checks, hFirst, hPass⟩ := hFirst
    have hEval := Choreo.eval_bind round (S.sumcheckWith ![0, 1] quarticCodec k Unit)
      tables first (compressedRoundTranscript k (Fin.tail messages) (Fin.tail challenges))
    rw [hFirst] at hEval
    have hTail := ih (fixed.append (challenges 0)) (Fin.tail messages)
      (Fin.tail challenges) (Fin.tail claims) (fun i => hStep i.succ)
    dsimp only
    erw [hEval]
    refine ⟨List.forall_mem_append.mpr ⟨hPass, hTail.1⟩, hTail.2.trans ?_⟩
    simp only [FixedPoint.append, List.ofFn_succ, List.append_assoc, List.singleton_append]
    rfl

/-- An accepting replay supplies the protocol's final claim, point and unchanged columns. -/
theorem portAwareValue_replay_refines : PortAwareValueReplayRefines := by
  intro n writers ch claim messages nonces openings tables drawn point unused hReplay
  unfold portAwareValueReplay at hReplay
  obtain ⟨⟨finalClaim, draws⟩, rest, hRounds, hEnd⟩ := runReplay_bind_ok hReplay
  have hFinal : finalClaim = portAwareValueExpected ch (fun i => draws[i]) openings := by
    by_contra h
    simp only [ite_eq_right h, failWith, FS.runReplay_bind, FS.runReplay] at hEnd
    contradiction
  simp [hFinal] at hEnd
  cases hEnd
  have hChain := value_rounds writers ch (FixedPoint.initial n) tables
    (fun i => messages[i]) (fun i => point[i]) (claimChain claim messages point)
    (claimChain_succ claim messages point)
  rw [claimChain_zero, rounds_claimChain hRounds] at hChain
  simp only [ofFn_getElem_eq_toList, FixedPoint.initial, List.nil_append] at hChain
  have hCheck := portAwareValue_final_check_matches_rust n writers ch
    (claim, FixedPoint.initial n) tables
    (compressedRoundTranscript n (fun i => messages[i]) (fun i => point[i])) openings
  refine ⟨hCheck.1.mpr ⟨hChain.1, ?_⟩, hCheck.2.trans ?_⟩
  · erw [hChain.2]
    dsimp only [FixedPoint.point]
    rw [← ofFn_getElem_eq_toList point, Spartan.columnPoint_ofFn]
    exact hFinal
  · exact congrArg (fun result => ((result.1.2, openings), result.2)) hChain.2

/-- The RAM batching coefficient selects the same formula when there are no writers. -/
theorem portAwareValue_extends_native : PortAwareValueExtendsNative := by
  intro n γv γf w r₅ r₄ values
  have array (v : Vector F128 n) : Array.ofFn (fun i : Fin n => v[i]) = v.toArray :=
    congrArg Vector.toArray (Vector.ofFn_getElem (xs := v))
  simp only [Memory.Value.expected, portAwareValueExpected, ofFn_getElem_eq_toList, array]
  simp

/-- The admitted input and image evaluations give the history before cycle zero. -/
theorem initialMemory_matches_executable : InitialMemoryMatchesExecutable := by
  intro config input data native ha hp
  dsimp only
  refine ⟨rfl, ?_⟩
  rw [Memory.Value.ramInitialImage, ha, hp, Vector.toArray_ofFn, Vector.toArray_ofFn,
    WordEvaluation.segment_eq_wordsEval, WordEvaluation.image_eq_wordsEval]
  let adm := config.admitted
  let p := input.read.claims.router.bitPoint
  change EvalContext.mleAt input.address (fun k => lift (adm.imageRam k ^^^ adm.inputRam k) p) =
    wordsEval adm.inputWords (Array.ofFn input.address) (Array.ofFn p) +
    wordsEval adm.imageWords (Array.ofFn input.address) (Array.ofFn p)
  rw [wordsEval_eq adm.logKRam_le _ _ adm.inputWords (segmentWords_pairwise _ _),
    wordsEval_eq adm.logKRam_le _ _ adm.imageWords adm.imageWords_pairwise, add_comm]
  simp only [EvalContext.mleAt, Admitted.wordAt_imageWords, Admitted.wordAt_inputWords,
    lift_bitvec_xor, mul_add, Finset.sum_add_distrib]
  rfl

/-- The value projection preserves partial claims and the earlier pending openings. -/
theorem valueMember_projects : ValueMemberProjects := by
  exact fun _ _ _ _ => ⟨fun _ _ _ => Iff.rfl, fun _ _ => Iff.rfl⟩

/-- The native update cancels the previous word, then odd record multiplicity leaves one XOR. -/
theorem historyApplies_agreed_record : HistoryAppliesAgreedRecord := by
  intro plan n t width trace cycle state row base parts inside record agreed before native
  funext word
  change trace.history cycle word ^^^ nativeWrite trace.accesses cycle word ^^^
    portIncrement trace.storeRecords cycle word.val = _
  rw [before, native, ← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor]
  cases record with
  | none => simp [portIncrement, show StraddleRecord.recordsAt trace.storeRecords cycle = []
      from agreed, Configured.postWithRecord]
  | some r =>
    obtain ⟨_, odd, same⟩ := agreed
    have hPort : portIncrement trace.storeRecords cycle word.val = laneIncrementAt r word.val := by
      refine xor_odd _ (fun other => laneIncrementAt other word.val) _ ?_ odd
      intro other member
      obtain ⟨hBase, hInc⟩ := same other member
      simp only [laneIncrementAt, hBase, hInc]
    rw [hPort]
    rfl

/-! ## From writes to the strict-prefix history -/

/-- Summing differences against the comparison weights interpolates the strict prefix. -/
private theorem weighted_prefix {n : ℕ} (r : Fin n → F128) (M : ℕ → F128) :
    ∑ i : Fin (2 ^ n), Protocol.lt (bits i) r * (M (i.val + 1) - M i.val) =
      (∑ j, Protocol.eq r (bits j) * M j.val) - M 0 := by
  have one : ∑ j, Protocol.eq r (bits j) = 1 := by
    simpa only [EvalContext.mleAt, mul_one] using Exec.mleAt_one r
  simp only [lt_tail, Finset.sum_mul, mul_assoc]
  rw [Finset.sum_comm]
  simp only [Exec.sum_lt_eq_range (fun i => M (i + 1) - M i), ← Finset.mul_sum,
    Finset.sum_range_sub]
  simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, one, one_mul]

/-- Evaluating the summand on the cube separates the change in RAM from the correction. -/
private theorem initial_value_claim {n writers : ℕ} (ch : ValueChallenges n)
    (tables : ValueColumn writers → Fin (2 ^ n) → F128) (target : F128)
    (M : ℕ → F128) (step : ∀ i : Fin (2 ^ n), M (i.val + 1) - M i.val =
      tables .ramRa i * tables .store i * tables .inc i + valueWritesTable tables i) :
    ((target, FixedPoint.initial n), tables) ∈ (valueSummand n writers ch).language ![0, 1] n ↔
      target = ch.valueCoefficient *
        (∑ j, Protocol.eq ch.readCycle (bits j) *
          (M j.val + ch.protectionWeight * tables .store j * tables .inc j)) +
        ch.finalCoefficient * M (2 ^ n) + (ch.valueCoefficient + ch.finalCoefficient) * M 0 := by
  let delta := fun i : ℕ => M (i + 1) - M i
  have total : ∑ i : Fin (2 ^ n), delta i.val = M (2 ^ n) - M 0 := by
    rw [Fin.sum_univ_eq_sum_range delta]
    exact Finset.sum_range_sub M _
  erw [Summand.mem_language]
  rw [eq_comm]
  refine iff_of_eq (congrArg (target = ·) ?_)
  calc
    _ = ch.valueCoefficient * (∑ i, Protocol.lt (bits i) ch.readCycle * delta i.val) +
        ch.finalCoefficient * (∑ i : Fin (2 ^ n), delta i.val) +
        ch.valueCoefficient * (∑ i, Protocol.eq ch.readCycle (bits i) *
          (ch.protectionWeight * tables .store i * tables .inc i)) := by
      simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Fintype.sum_equiv finFunctionFinEquiv _ _ fun vertex => ?_
      change (valueResidual ch tables (FixedPoint.initial n)).eval _ = _
      simp only [valueResidual, CMvPolynomial.eval_add, CMvPolynomial.eval_mul, initial_entry,
        historyWeightTable, protectionCorrectionTable, delta, step]
      ring
    _ = _ := by
      rw [total, show (∑ i, Protocol.lt (bits i) ch.readCycle * delta i.val) = _ from
        weighted_prefix ch.readCycle M]
      simp only [mul_add, Finset.sum_add_distrib, CharTwo.sub_eq_add, add_mul]
      ring

/-- A native increment is selected by both the RAM address and the store flag. -/
private theorem native_increment {n t : ℕ} (accesses : Fin (2 ^ t) → NativeAccess)
    (k : Fin (2 ^ n)) (b : Fin 6 → F128) (i : Fin (2 ^ t)) :
    lift (nativeWrite accesses i.val k) b =
      (if (accesses i).addressesRam ∧ (accesses i).word = k.val then 1 else 0) *
        (if (accesses i).isStore then 1 else 0) * lift (accesses i).inc b := by
  rw [nativeWrite, dite_eq_left i.isLt]
  dsimp only
  by_cases hStore : (accesses i).isStore = true
  · simp only [hStore, true_and, ite_true, mul_one, ite_mul, one_mul, zero_mul,
      apply_ite (fun word => lift word b), lift_zero]
  · simp only [hStore, Bool.false_eq_true, false_and, and_false, ite_false, lift_zero,
      mul_zero, zero_mul]

/-- The lifted difference of consecutive histories is the sum of both writes. -/
private theorem history_step {n t : ℕ} (initial : Fin (2 ^ n) → BitVec 64)
    (accesses : Fin (2 ^ t) → NativeAccess) (records : List StraddleRecord)
    (k : Fin (2 ^ n)) (b : Fin 6 → F128) (i : Fin (2 ^ t)) :
    let M := ramHistory initial (nativeWrite accesses) records
    lift (M (i.val + 1) k) b - lift (M i.val k) b =
      (if (accesses i).addressesRam ∧ (accesses i).word = k.val then 1 else 0) *
        (if (accesses i).isStore then 1 else 0) * lift (accesses i).inc b +
        lift (portIncrement records i.val k.val) b := by
  dsimp only
  rw [ramHistory, lift_bitvec_xor, lift_bitvec_xor, native_increment]
  ring

/-- At a Boolean read cycle, interpolation selects precisely the protected history there. -/
theorem valueClaim_is_history : ValueClaimIsHistory := by
  intro t n accesses records initial k bit j γV γF w target
  let M : ℕ → F128 := fun i => lift (ramHistory initial (nativeWrite accesses) records i k) (bits bit)
  have step (i : Fin (2 ^ t)) : M (i.val + 1) - M i.val =
      valueColumnsOf accesses records k (bits bit) .ramRa i *
        valueColumnsOf accesses records k (bits bit) .store i *
        valueColumnsOf accesses records k (bits bit) .inc i +
      valueWritesTable (valueColumnsOf accesses records k (bits bit)) i := by
    rw [valueWritesTable, Fin.sum_univ_one]
    exact history_step initial accesses records k (bits bit) i
  erw [initial_value_claim _ _ target M step]
  simp only [eq_bits, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  rfl

/-! ## Interpolation at the address of the read check -/

section Trace

variable {plan : Occupancy} {n t : ℕ} {width : Family → ℕ}
  (trace : PortTrace plan n t width) (a : Fin n → F128) (b : Fin 6 → F128)

/-- The history at an arbitrary address, before fixing the read cycle. -/
private def memoryValue (cycle : ℕ) : F128 :=
  ∑ k, Protocol.eq a (bits k) * lift (trace.history cycle k) b

/-- The store indicator and increment are constant in the address. -/
private theorem store_columns (i : Fin (2 ^ t)) :
    valueColumnsAt trace a b .store i = trace.store i ∧
    valueColumnsAt trace a b .inc i = lift (trace.accesses i).inc b := by
  have one : ∑ k, Protocol.eq a (bits k) = 1 := by
    simpa only [EvalContext.mleAt, mul_one] using Exec.mleAt_one a
  simp only [valueColumnsAt, Occupancy.valueColumn, valueColumnsOf, ← Finset.sum_mul,
    one, one_mul, PortTrace.store, and_self]

/-- The port sum interpolates the port increment, including the plan with no writer. -/
private theorem writer_sum (i : Fin (2 ^ t)) :
    valueWritesTable (valueColumnsAt trace a b) i =
      ∑ k : Fin (2 ^ n), Protocol.eq a (bits k) *
        lift (portIncrement trace.storeRecords i.val k.val) b := by
  simp only [valueWritesTable, valueColumnsAt, Occupancy.valueColumn, valueColumnsOf,
    Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  cases plan
  · simp only [no_writer, lift_zero, mul_zero, Finset.sum_const_zero, smul_zero]
  · exact one_smul ℕ _
  · exact one_smul ℕ _

/-- The value columns give the change of the interpolated history on each cycle. -/
private theorem memory_step (i : Fin (2 ^ t)) :
    memoryValue trace a b (i.val + 1) - memoryValue trace a b i.val =
      valueColumnsAt trace a b .ramRa i * valueColumnsAt trace a b .store i *
        valueColumnsAt trace a b .inc i + valueWritesTable (valueColumnsAt trace a b) i := by
  obtain ⟨store, inc⟩ := store_columns trace a b i
  rw [store, inc, writer_sum, memoryValue, memoryValue, ← Finset.sum_sub_distrib]
  simp only [valueColumnsAt, Occupancy.valueColumn, valueColumnsOf, Finset.sum_mul,
    ← Finset.sum_add_distrib, ← mul_sub, PortTrace.history, history_step, PortTrace.store]
  exact Finset.sum_congr rfl fun _ _ => by ring

/-- Splitting the read cube interpolates the mask separately from the store correction. -/
private theorem protected_read (ws : List (ℕ × ℕ))
    (comparisons : (p : Fin plan.readers) → ComparisonDraw (width (plan.family p)))
    (draws : ProtectionDraws n plan.readers) (point : FixedPoint (n + t) 0) :
    let shape := straddleShape plan n t
    let address := readAddressPoint shape point.point
    let cycle := readCyclePoint shape point.point
    let columns := valueColumnsAt trace address b
    (readOpeningsAt shape point (readColumnsOf trace ws comparisons draws b)).value =
      ∑ j, Protocol.eq cycle (bits j) * (memoryValue trace address b j.val +
        draws.coefficient * tableValue (maskTable n ws) address * columns .store j *
          columns .inc j) := by
  let shape := straddleShape plan n t
  let x := readAddressPoint shape point.point
  let y := readCyclePoint shape point.point
  dsimp only [readOpeningsAt, readColumnsOf]
  rw [table_sum]
  simp only [split_basis shape point.point]
  erw [sum_read_cube shape (fun k j => Protocol.eq x (bits k) * Protocol.eq y (bits j) *
    (lift (trace.history j.val k) b + draws.coefficient * maskTable n ws k *
      trace.store j * lift (trace.accesses j).inc b)), Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  obtain ⟨store, inc⟩ := store_columns trace x b j
  rw [store, inc, table_sum]
  simp only [memoryValue, Finset.mul_sum, Finset.sum_mul, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun _ _ => by ring

end Trace

/-- The public initial value cancels, leaving exactly the two reported discrepancies. -/
theorem readOutput_feeds_value : ReadOutputFeedsValue := by
  intro plan n t width trace ws comparisons vector b point reported final γV γF
  let shape := straddleShape plan n t
  let a := readAddressPoint shape point.point
  let draws := ProtectionVector.draws (plan := plan) (logK := n) vector
  dsimp only
  erw [initial_value_claim _ _ _ _ (memory_step trace a b)]
  dsimp only
  rw [protected_read trace b ws comparisons draws point, ← sub_eq_zero]
  change γV * reported.value + γF * final + (γV + γF) * memoryValue trace a b 0 -
    (γV * _ + γF * memoryValue trace a b (2 ^ t) + (γV + γF) * memoryValue trace a b 0) = 0 ↔
    γV * (reported.value - _) + γF * (final - memoryValue trace a b (2 ^ t)) = 0
  exact iff_of_eq (congrArg (· = (0 : F128)) (by ring))

/-! ## The two RAM coefficients -/

section Coefficients

variable {config : PortConfig} (input : ValueInput config) (data : config.Oracle.Data)

/-- The two discrepancies in draw order, before the verifier samples either coefficient. -/
private def valueErrors : Fin 2 → F128 :=
  ![input.openings.value - (readOpeningsAt config.shape input.point (input.read.columns data)).value,
    input.ramFinal - input.memoryAt data (2 ^ config.logT)]

/-- The read openings outside the fold stay pending even when both discrepancies vanish. -/
private theorem value_input_iff :
    (input, data) ∈ valueInputLanguage config ↔ input.Pending data ∧ valueErrors input data = 0 := by
  let actual := readOpeningsAt config.shape input.point (input.read.columns data)
  have openings : input.openings = actual ↔ input.openings.ramRa = actual.ramRa ∧
      input.openings.value = actual.value ∧ input.openings.portRa = actual.portRa ∧
      input.openings.portWa = actual.portWa := by
    cases input.openings
    cases actual
    simp
  change input.read.Pending data ∧ input.openings = actual ∧
    input.ramFinal = input.memoryAt data (2 ^ config.logT) ↔ _
  rw [openings]
  constructor
  · rintro ⟨pending, ⟨ra, value, reads, writes⟩, final⟩
    refine ⟨⟨pending, ra, reads, writes⟩, ?_⟩
    funext i
    fin_cases i
    · exact sub_eq_zero.mpr value
    · exact sub_eq_zero.mpr final
  · rintro ⟨⟨pending, ra, reads, writes⟩, zero⟩
    exact ⟨pending, ⟨ra, sub_eq_zero.mp (congrFun zero 0), reads, writes⟩,
      sub_eq_zero.mp (congrFun zero 1)⟩

/-- After the draw the sole new condition is orthogonality to the discrepancy vector. -/
private theorem value_output_iff (c : Fin 2 → F128) :
    ((input, c), data) ∈ valueCoefficientLanguage config ↔
      input.Pending data ∧ c ⬝ᵥ valueErrors input data = 0 := by
  refine and_congr_right fun _ => ?_
  have target : input.target c = c 0 * input.openings.value + c 1 * input.ramFinal +
      (c 0 + c 1) * input.initialMemory := by
    unfold ValueInput.target
    ring
  rw [target, dotProduct, Fin.sum_univ_two]
  exact readOutput_feeds_value (config.trace data) config.protectedWords
    (comparisonDraws input.read.claims) input.read.vector input.read.claims.router.bitPoint
    input.point input.openings input.ramFinal (c 0) (c 1)

end Coefficients

/-- An honest RAM value fold has zero completeness error. -/
theorem valueCoefficient_complete : ValueCoefficientComplete := by
  intro config oracle
  refine Choreo.PerfectlyComplete.completeness ?_ oracle
  rintro ⟨input, data⟩ w hInput obs hObs
  simp only [Choreo.jointRun, valueCoefficientDraw, Choreo.withInputOracles,
    Choreo.jointRunAux_challenge, Choreo.jointRunAux_finish, simulateQ_pure,
    Choreo.VerifierComp.eval_monadPure] at hObs
  obtain ⟨c, _, hEnd⟩ := OracleComp.mem_support_bind_peel _ _ hObs
  rw [LawfulMonad.pure_bind] at hEnd
  obtain rfl := OracleComp.eq_of_mem_support_pure _ hEnd
  obtain ⟨pending, valid⟩ := (value_input_iff input data).mp hInput
  exact ⟨rfl, (value_output_iff input data c).mpr ⟨pending, by rw [valid, dotProduct_zero]⟩⟩

/-- A false RAM claim passes the linear fold with probability at most $1/2^{128}$. -/
theorem valueCoefficient_round_by_round_sound : ValueCoefficientRoundByRoundSound := by
  intro config
  have batch : Batching.IsGeneratorBatch (CoreDefinitions.independentGenerator (Fin 2) F128)
      (valueCoefficientDraw config) (valueInputLanguage config) (valueCoefficientLanguage config) := by
    rintro ⟨input, data⟩ hFalse
    by_cases pending : input.Pending data
    · refine ⟨valueErrors input data, fun zero =>
        hFalse ((value_input_iff input data).mpr ⟨pending, zero⟩), ?_⟩
      exact fun c h => ((value_output_iff input data c).mp h).2
    · exact ⟨1, one_ne_zero, fun c h => (pending ((value_output_iff input data c).mp h).1).elim⟩
  refine batch.rbrSoundness (ε := fieldShare 1) fun v hv => ?_
  rw [fieldShare, ENNReal.coe_div (by simp : (Fintype.card F128 : ℝ≥0) ≠ 0),
    ENNReal.coe_natCast, ENNReal.coe_natCast, Nat.cast_one]
  exact (CoreDefinitions.prob_dotProduct_independentGenerator_eq_zero v hv).le

/-- The RAM fold has the same knowledge error with the witness attached. -/
theorem valueCoefficient_knowledge_sound : ValueCoefficientKnowledgeSound := by
  exact fun config => Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (valueCoefficient_round_by_round_sound config)

/-- The value coefficients contribute one linear term on every path. -/
theorem valueCoefficient_path_error_le : ValueCoefficientPathErrorLe := by
  intro path
  exact (draw_error (α := Fin 2 → F128) 1 path).le.trans_eq (by rw [Nat.cast_one])

/-- The replay combines the two reported RAM values in the native order. -/
theorem valueCoefficient_replay_refines : ValueCoefficientReplayRefines := by
  intro config input data native drawn coefficients unused hVal hFinal ha hp hInput hReplay
  unfold valueCoefficientReplay at hReplay
  obtain ⟨v, rest, hV, hRest⟩ := runReplay_bind_ok hReplay
  obtain ⟨f, tail, hF, hEnd⟩ := runReplay_bind_ok hRest
  cases hEnd
  refine ⟨?_, fun _ h => (nomatch h), rfl, ?_⟩
  · cases drawn <;> simp [challenge, FS.runReplay, drawFits, maxChallengeBytes] at hV
    rename_i first remaining
    obtain ⟨rfl, rfl⟩ := hV
    cases remaining <;> simp [challenge, FS.runReplay, drawFits, maxChallengeBytes] at hF
    obtain ⟨rfl, rfl⟩ := hF
    rfl
  · have initial := (initialMemory_matches_executable config input data native ha hp).2
    dsimp only [Memory.Value.ramInput, ValueInput.target]
    rw [hVal, hFinal, hInput, initial]

end BinaryJoltQed.Piop.Straddle
