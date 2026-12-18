import BinaryJoltQed.Piop.Router.Cycles.Proofs.OpeningValues
import BinaryJoltQed.Piop.Router.Cycles.Proofs.SharedDraws
import BinaryJoltQed.Piop.Router.Cycles.Statements

/-!
# Completeness and soundness of the router cycle Sum-check

## Main statements

* `routerCycles_complete`: proof of `RouterCyclesComplete`.
* `routerCycles_round_by_round_sound`: proof of `RouterCyclesRoundByRoundSound`.
* `routerCycles_knowledge_sound`: proof of `RouterCyclesKnowledgeSound`.
* `routerCycles_carries_deferred_claims`: proof of `RouterCyclesCarriesDeferredClaims`.
-/

namespace BinaryJoltQed.Piop.Router.Cycles

noncomputable section

open scoped ENNReal NNReal Interactive.Choreo.ProtocolNotation
open Interactive Interaction Sumcheck CoreDefinitions OracleComp
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages.Router.Cycles (Values)

variable {admitted : Admitted} (input : Input admitted)

/-- The weighted sum of the five members, with a copy of the table for each. -/
private abbrev members := Summand.sumOf (memberSummand admitted input)

/-- The first step with the public input fixed. -/
private def combine : Choreo.OracleScript Unit (bitsOracle admitted)
    (F128 × (Fin 5 → F128) × ((i : Fin 5) → (memberSummand admitted input i).Stmt admitted.logT))
    (bitsOracle admitted)
    (Batching.combineClaimsProtocolSpec (Fin 5 → F128)) Unit Unit :=
  fun _ => Batching.combineClaims (B := bitsOracle admitted)
    (Stmt := fun k => (memberSummand admitted input k).Stmt admitted.logT)
    (independentGenerator (Fin 5) F128) Unit (initialClaims admitted input)

/-- Run the compressed loop on the diagonal map from the attached oracle. -/
private def rounds : Choreo.OracleScript (F128 × (members input).Stmt admitted.logT)
    (bitsOracle admitted) (F128 × (members input).Stmt 0) ((members input).Oracle 0)
    (quinticCodec.sumcheckProtocolSpec admitted.logT) Unit Unit :=
  protocol
    input claim, oracles table
    run (members input).sumcheckWith ![0, 1] quinticCodec admitted.logT Unit
      using OracleMap.tuple fun _ => table

/-- The last message and terminal check, projecting the first copy back out. -/
private def report : Choreo.OracleScript (F128 × (members input).Stmt 0)
    ((members input).Oracle 0) (Output admitted) (bitsOracle admitted) valuesProtocolSpec Unit Unit :=
  protocol
    input (s, (β, fixed)), oracles tables
    prover sends values : Values :=
      openingsAt admitted input.slotPoint (cyclePointOf fixed) (tables 0)
    verifier checks "router cycles" :
      s = ∑ k, β k * (Protocol.eq input.outerCyclePoint (cyclePointOf fixed) *
        memberOutput input.slotPoint values k)
    output ⟨input.slotPoint, cyclePointOf fixed, values⟩,
      oracles (OracleMap.component _ 0).comp tables

/-- The protocol factors definitionally once the input is fixed. -/
private theorem protocol_blocks :
    «protocol» admitted input =
      (combine input ()).bind fun claim => (rounds input claim).bind (report input) := rfl

/-- Every member has fixed the same coordinates and reads the same table as member zero. -/
private def Aligned (k : ℕ) (stmt : (members input).Stmt k)
    (tables : ((members input).Oracle k).Data) : Prop :=
  (∀ i, stmt.2 i = stmt.2 0) ∧ (∀ i, tables i = tables 0)

/-- Fixing the next coordinate appends the same challenge to all five lists. -/
private theorem aligned_fix {k : ℕ} (r : F128) (stmt : (members input).Stmt (k + 1))
    (tables : ((members input).Oracle (k + 1)).Data) (h : Aligned input (k + 1) stmt tables) :
    Aligned input k ((members input).fixStmt r stmt) (((members input).fixOracle r).f tables) := by
  refine ⟨fun i => Subtype.ext ?_, h.2⟩
  exact congrArg (fun l : FixedCycleCoordinates admitted (k + 1) => l.val ++ [r]) (h.1 i)

/-- For honest openings the terminal equation is precisely the final Sum-check claim. -/
private theorem terminal_iff (s : F128) (stmt : (members input).Stmt 0)
    (tables : ((members input).Oracle 0).Data) (h : Aligned input 0 stmt tables) :
    ((s, stmt), tables) ∈ (members input).language ![0, 1] 0 ↔
      s = ∑ k, stmt.1 k * (Protocol.eq input.outerCyclePoint (cyclePointOf stmt.2) *
        memberOutput input.slotPoint
          (openingsAt admitted input.slotPoint (cyclePointOf stmt.2) (tables 0)) k) := by
  rw [← Summand.combinedLanguage_gridSum]
  refine iff_of_eq (congrArg (s = ·) ?_)
  change (∑ k, stmt.1 k * Summand.gridSum (memberSummand admitted input) ![0, 1] 0 k
    (stmt.2 k) tables) = _
  refine Finset.sum_congr rfl fun k _ => congrArg (stmt.1 k * ·) ?_
  have ht : tables = fun _ => tables 0 := funext h.2
  conv_lhs => rw [ht, h.1 k]
  exact gridSum_terminal (tables 0) input k (stmt.2 0)

/-- Combining the folds at a given weight vector is the initial weighted grid sum. -/
private theorem initial_iff (β : Fin 5 → F128) (w : BitTable admitted) :
    ((β ⬝ᵥ input.folds, β, fun _ => FixedCycleCoordinates.initial admitted), fun _ => w) ∈
      (members input).language ![0, 1] admitted.logT ↔
      β ⬝ᵥ input.folds = β ⬝ᵥ memberCubeSum admitted input w := by
  rw [← Summand.combinedLanguage_gridSum]
  exact iff_of_eq (congrArg (β ⬝ᵥ input.folds = ·)
    (congrArg (β ⬝ᵥ ·) (funext (gridSum_initial w input))))

/-- The loop preserves true claims and alignment of all five copies. -/
private theorem rounds_complete :
    Choreo.PerfectlyComplete (rounds input)
      {q | (q.1.1, fun _ => q.1.2) ∈ (members input).language ![0, 1] admitted.logT ∧
        Aligned input admitted.logT q.1.1.2 (fun _ => q.1.2)}
      ((members input).relation ![0, 1] (fun k x o _ => Aligned input k x o) 0) := by
  have lawful : quinticCodec.Lawful (Rule.grid ![0, 1]) :=
    (Codec.omitCoeff_lawful_iff _ _).mpr (Rule.coeffWeight_boolean_of_ne_zero (by decide))
  have complete := (members input).sumcheckWith_perfectlyComplete ![0, 1] quinticCodec lawful
    admitted.logT (fun k x o (_ : Unit) => Aligned input k x o)
    (fun r x o _ => aligned_fix input r x o)
  rintro ⟨claim, w⟩ u h obs hobs
  simp only [Choreo.jointRun, rounds, Choreo.withInputOracles, Choreo.jointRunAux_mapBundle] at hobs
  exact complete (claim, fun _ => w) u h obs hobs

/-- Honest reporting sends the true openings and passes the final equation. -/
private theorem report_complete :
    Choreo.PerfectlyComplete (report input)
      ((members input).relation ![0, 1] (fun k x o _ => Aligned input k x o) 0)
      {q | q.1 ∈ outputLanguage admitted} := by
  rintro ⟨⟨s, stmt⟩, tables⟩ u ⟨claim, aligned⟩ obs hobs
  have equation := (terminal_iff input s stmt tables aligned).mp claim
  obtain ⟨β, fixed⟩ := stmt
  simp only [Choreo.jointRun, report, Choreo.withInputOracles, Choreo.jointRunAux_send,
    Choreo.liftUnif_pure, pure_bind, Choreo.jointRunAux_finish,
    simulateQ_pure, support_pure, Set.mem_singleton_iff] at hobs
  subst obs
  refine ⟨?_, rfl⟩
  dsimp only [OracleMap.weaken, Choreo.PrefixOf.map, OracleMap.comp, OracleMap.id, Function.comp_apply]
  simp only [equation, decide_true]
  rfl

/-- The router cycle Sum-check is complete with error zero. -/
theorem routerCycles_complete : RouterCyclesComplete := by
  intro admitted oracle
  apply Choreo.PerfectlyComplete.completeness
  rintro ⟨input, w⟩ u h obs hobs
  rw [show Choreo.jointRun («protocol» admitted) input w u =
    Choreo.jointRun (fun _ : Unit =>
      (combine input ()).bind fun claim => (rounds input claim).bind (report input)) () w u by
        unfold Choreo.jointRun
        rw [protocol_blocks]] at hobs
  have first : Choreo.PerfectlyComplete (combine input)
      {q | (input, q.1.2) ∈ inputLanguage admitted}
      {q | (q.1.1, fun _ => q.1.2) ∈ (members input).language ![0, 1] admitted.logT ∧
        Aligned input admitted.logT q.1.1.2 (fun _ => q.1.2)} := by
    rintro ⟨_, table⟩ state folds result hresult
    simp only [Choreo.jointRun, combine, Batching.combineClaims, Choreo.withInputOracles,
      Choreo.jointRunAux_challenge, Choreo.jointRunAux_finish, pure_bind, simulateQ_pure,
      support_bind, support_pure, Set.mem_iUnion, Set.mem_singleton_iff, exists_prop,
      Choreo.VerifierComp.eval_monadPure] at hresult
    obtain ⟨β, -, rfl⟩ := hresult
    exact ⟨rfl, (initial_iff input β table).mpr (congrArg (β ⬝ᵥ ·) (funext folds)),
      fun _ => rfl, fun _ => rfl⟩
  exact (first.bind ((rounds_complete input).bind (report_complete input))) ((), w) u h obs hobs

section Deferred

variable {ι : Type}
  (residual : ι → (Fin 17 → F128) → BitTable admitted → Fin (2 ^ admitted.logT) → F128)
  (carried : (Fin 17 → F128) → BitTable admitted → Prop)

/-- Claims at the slot point and residuals with the challenges so far bound. -/
private def Pending (w : BitTable admitted) (pre : List F128) (k : ℕ) : Prop :=
  carried input.slotPoint w ∧
    ∀ i, VanishesAfter (residual i input.slotPoint w) pre k

/-- In a false conjunction, choose one failed conjunct before the next draw. -/
private theorem pending_bound (w : BitTable admitted) (pre : List F128) (k : ℕ)
    (failed : ¬ Pending input residual carried w pre (k + 1)) :
    Pr{let r ← $ᵗ F128}[Pending input residual carried w (pre ++ [r]) k] ≤
      (((5 : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞) := by
  by_cases hc : carried input.slotPoint w
  · obtain ⟨i, hi⟩ := not_forall.mp (fun h => failed ⟨hc, h⟩)
    have bound := prob_vanishesAfter (residual i input.slotPoint w) pre k hi
    refine ((prEvent_mono _ _ _ fun _ h => h.2 i).trans bound).trans ?_
    rw [ENNReal.coe_div (by simp), ENNReal.coe_natCast, ← one_div]
    exact ENNReal.div_le_div_right (by norm_num) _
  · exact (prEvent_eq_zero_of_forall_not _ _ fun _ h => hc h.1).trans_le bot_le

/-- At the start, vanishing on every suffix entails vanishing at each Boolean cycle. -/
private theorem pending_initial (w : BitTable admitted)
    (h : Pending input residual carried w [] admitted.logT) :
    ResidualsVanish residual input.slotPoint w := by
  intro i j
  obtain ⟨v, rfl⟩ := finFunctionFinEquiv.surjective j
  have hv := h.2 i (fun l => ((v l : ℕ) : F128))
  rwa [Spartan.columnPoint_nil, CompPoly.CMlPolynomialEval.eval_ofFn_boolean] at hv

/-- True output residuals supply the unique empty suffix at the end of the loop. -/
private theorem pending_terminal (w : BitTable admitted) (fixed : FixedCycleCoordinates admitted 0)
    (hc : carried input.slotPoint w)
    (h : ResidualsVanishAt residual input.slotPoint fixed.toPoint w) :
    Pending input residual carried w fixed.val 0 := by
  refine ⟨hc, fun i y => ?_⟩
  rw [show y = Fin.elim0 from Subsingleton.elim _ _, columnPoint_fixed, eval_table_eq_mleAt]
  exact h i

/-- Only aligned states are reachable. On them we require both the sum and the pending claims. -/
private def roundLanguage (k : ℕ) :
    Set ((F128 × (members input).Stmt k) × ((members input).Oracle k).Data) :=
  {q | Aligned input k q.1.2 q.2 →
    q ∈ (members input).language ![0, 1] k ∧
      Pending input residual carried (q.2 0) (q.1.2.2 0).val k}

/-- A false sum uses ArkLib's round bound. Otherwise the pending claims use the same draw. -/
private theorem round_sound (k : ℕ) :
    (Choreo.oracleVerifier ((members input).roundWith ![0, 1] quinticCodec k)).rbrSoundnessUsing
      (roundLanguage input residual carried (k + 1)) (roundLanguage input residual carried k)
      ⟨Choreo.uniformDraw quinticCodec.roundProtocolSpec⟩
      (fun _ => (((5 : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞)) := by
  apply sound_of_pointwise
  rintro ⟨⟨s, stmt⟩, tables⟩ failed
  have aligned : Aligned input (k + 1) stmt tables := by
    by_contra h
    exact failed fun ha => (h ha).elim
  by_cases claim : ((s, stmt), tables) ∈ (members input).language ![0, 1] (k + 1)
  · have hp : ¬ Pending input residual carried (tables 0) (stmt.2 0).val (k + 1) :=
      fun h => failed fun _ => ⟨claim, h⟩
    refine RBRSoundnessTree.toRbrSoundnessUsing _ _ _ _ _ fun _ _ => .messageKeep fun msg => ?_
    refine .oracleChallenge
      (fun r => Pending input residual carried (tables 0) ((stmt.2 0).val ++ [r]) k)
      (fun _ => pending_bound input residual carried _ _ _ hp) fun r =>
      .done fun bad acc => bad ?_
    rw [Choreo.oracleVerifier_validAcceptance_iff] at acc
    exact (acc.2 (aligned_fix input r stmt tables aligned)).2
  · refine soundAt_of_verifier ((members input).roundWith_rbrSoundness ![0, 1] quinticCodec k)
      ((s, stmt), tables) claim ?_
    rintro ⟨msg, r, ⟨⟩⟩ acc
    rw [Choreo.oracleVerifier_validAcceptance_iff] at acc ⊢
    exact ⟨acc.1, (acc.2 (aligned_fix input r stmt tables aligned)).1⟩

/-- Repeat the shared-draw round over every remaining coordinate. -/
private theorem loop_sound (n : ℕ) :
    (Choreo.oracleVerifier ((members input).sumcheckWith ![0, 1] quinticCodec n)).rbrSoundnessUsing
      (roundLanguage input residual carried n) (roundLanguage input residual carried 0)
      ⟨Choreo.uniformDraw (quinticCodec.sumcheckProtocolSpec n)⟩ (quinticCodec.sumcheckRbrError n) := by
  refine Choreo.rbrSoundness_repeatDown (T := fun k => F128 × (members input).Stmt k)
    (B := (members input).Oracle) (W := fun _ => Unit)
    (p := fun _ => quinticCodec.roundProtocolSpec) n
    (fun k => (members input).roundWith ![0, 1] quinticCodec k)
    ((members input).sumcheckWith ![0, 1] quinticCodec 0) (roundLanguage input residual carried)
    _ (fun k => round_sound input residual carried k) ?_
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨q, o⟩ h =>
    .done fun _ acc => h ?_
  erw [Choreo.oracleVerifier_validAcceptance_iff] at acc
  exact acc.2

/-- Pull the initial round language back along the diagonal oracle map. -/
private def combinedLanguage :
    Set ((F128 × (members input).Stmt admitted.logT) × (bitsOracle admitted).Data) :=
  {q | (q.1, fun _ => q.2) ∈ roundLanguage input residual carried admitted.logT}

/-- If the carried claims hold, a false fold vector requires orthogonal batching weights. -/
private theorem combine_sound :
    (Choreo.oracleVerifier (combine input)).rbrSoundnessUsing
      {q | (input, q.2) ∈ carriedInputLanguage residual carried}
      (combinedLanguage input residual carried)
      ⟨Choreo.uniformDraw (Batching.combineClaimsProtocolSpec (Fin 5 → F128))⟩
      (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨u, w⟩ failed => ?_
  let good (β : Fin 5 → F128) :=
    β ⬝ᵥ input.folds = β ⬝ᵥ memberCubeSum admitted input w ∧
      Pending input residual carried w [] admitted.logT
  refine .oracleChallenge good (fun _ => ?_) fun β => .done fun bad acc => bad ?_
  · change Pr{let β ← $ᵗ (Fin 5 → F128)}[good β] ≤ _
    by_cases hp : Pending input residual carried w [] admitted.logT
    · have hne : input.folds - memberCubeSum admitted input w ≠ 0 := by
        intro he
        exact failed ⟨congrFun (sub_eq_zero.mp he), hp.1, pending_initial input residual carried w hp⟩
      have bound := prob_dotProduct_independentGenerator_eq_zero _ hne
      rw [one_div] at bound
      refine (prEvent_mono _ _ _ fun β h => ?_).trans bound.le
      change β ⬝ᵥ (input.folds - memberCubeSum admitted input w) = 0
      rw [dotProduct_sub, h.1, sub_self]
    · exact (prEvent_eq_zero_of_forall_not _ _ fun _ h => hp h.2).trans_le bot_le
  · erw [Choreo.oracleVerifier_validAcceptance_iff] at acc
    have h := acc.2 ⟨fun _ => rfl, fun _ => rfl⟩
    exact ⟨(initial_iff input β w).mp h.1, h.2⟩

/-- The diagonal map presents exactly the five copies used by the loop. -/
private theorem rounds_sound :
    (Choreo.oracleVerifier (rounds input)).rbrSoundnessUsing
      (combinedLanguage input residual carried) (roundLanguage input residual carried 0)
      ⟨Choreo.uniformDraw (quinticCodec.sumcheckProtocolSpec admitted.logT)⟩
      (quinticCodec.sumcheckRbrError admitted.logT) := by
  apply sound_of_pointwise
  rintro ⟨q, w⟩ failed
  refine soundAt_of_verifier (loop_sound input residual carried admitted.logT)
    (q, fun _ => w) failed ?_
  intro tr acc
  erw [Choreo.oracleVerifier_validAcceptance_iff] at acc ⊢
  unfold rounds Choreo.withInputOracles at acc
  erw [Choreo.eval_mapBundle] at acc
  exact acc

/-- With true output openings, the last check implies the sum and all pending claims. -/
private theorem report_sound :
    (Choreo.oracleVerifier (report input)).rbrSoundnessUsing (roundLanguage input residual carried 0)
      (carriedOutputLanguage residual carried) ⟨Choreo.uniformDraw valuesProtocolSpec⟩
      (fun _ => 0) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _
    fun ⟨⟨s, stmt⟩, tables⟩ failed => .messageKeep fun values => .done fun _ acc =>
      failed fun aligned => ?_
  erw [Choreo.oracleVerifier_validAcceptance_iff] at acc
  have hv : values = openingsAt admitted input.slotPoint (cyclePointOf stmt.2) (tables 0) :=
    acc.2.1
  have equation : s = ∑ k, stmt.1 k * (Protocol.eq input.outerCyclePoint (cyclePointOf stmt.2) *
      memberOutput input.slotPoint values k) :=
    of_decide_eq_true (acc.1 _ List.mem_cons_self)
  rw [hv] at equation
  exact ⟨(terminal_iff input s stmt tables aligned).mpr equation,
    pending_terminal input residual carried (tables 0) (stmt.2 0) acc.2.2.1 acc.2.2.2⟩

/-- Compose the three blocks with the public input fixed at the start of the game. -/
private theorem carried_sound :
    (Choreo.oracleVerifier («protocol» admitted)).rbrSoundnessUsing
      (carriedInputLanguage residual carried) (carriedOutputLanguage residual carried)
      ⟨Choreo.uniformDraw (routerCyclesProtocolSpec admitted.logT)⟩
      (routerCyclesRoundError admitted.logT) := by
  apply sound_of_pointwise
  rintro ⟨statement, w⟩ failed
  have tail := Choreo.rbrSoundnessUsing_bind (rounds statement) (report statement)
    (rounds_sound statement residual carried) (report_sound statement residual carried)
  have full := Choreo.rbrSoundnessUsing_bind (combine statement)
    (fun q => (rounds statement q).bind (report statement))
    (combine_sound statement residual carried) tail
  unfold routerCyclesProtocolSpec configuredCoreSpec
  simp only [Choreo.uniformDraw_append]
  refine soundAt_of_verifier full ((), w) failed ?_
  intro tr acc
  rw [Choreo.oracleVerifier_validAcceptance_iff] at acc ⊢
  rw [protocol_blocks] at acc
  exact acc

end Deferred

/-- The router cycle Sum-check is round-by-round sound with the errors of
`routerCyclesRoundError`. -/
theorem routerCycles_round_by_round_sound : RouterCyclesRoundByRoundSound := by
  intro admitted
  have sound := carried_sound (admitted := admitted) (ι := Empty) (fun i => nomatch i)
    (fun _ _ => True)
  refine (Choreo.rbrSoundness_iff_uniformDraw _ _ _ _).2 ?_
  simpa [carriedInputLanguage, carriedOutputLanguage, ResidualsVanish, ResidualsVanishAt]
    using sound

/-- The router cycle Sum-check is round-by-round knowledge sound with an empty auxiliary
witness. -/
theorem routerCycles_knowledge_sound : RouterCyclesKnowledgeSound := by
  intro admitted
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing (routerCycles_round_by_round_sound admitted)

/-- The router cycle Sum-check stays round-by-round sound with the carried claims and the
deferred residuals added to both languages. -/
theorem routerCycles_carries_deferred_claims : RouterCyclesCarriesDeferredClaims := by
  intro admitted ι residual carried
  exact carried_sound residual carried

end

end BinaryJoltQed.Piop.Router.Cycles
