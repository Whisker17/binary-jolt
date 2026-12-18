import BinaryJoltQed.Piop.Router.Cycles.Proofs.OpeningValues
import BinaryJoltQed.Piop.Router.Cycles.Proofs.SharedDraws

/-!
# The common Sum-check core of native and hosted router members

Native and hosted cycle members share one Sum-check. Under terminal agreement, the same rounds
also test a pending predicate within the existing error bounds.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Cycles.Core

open scoped ENNReal NNReal Interactive.Choreo.ProtocolNotation
open Interactive Interaction Sumcheck CoreDefinitions OracleComp CPoly
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

attribute [local instance] fieldComparison lawfulFieldComparison

variable {admitted : Admitted} {B : OracleBundle} {Stmt : Type}

/-- Evaluating after fixing a prefix gives the original polynomial at the concatenated point. -/
private theorem eval_prefix (member : CycleMember admitted B) (data : B.Data)
    {k : ℕ} (fixed : FixedCycleCoordinates admitted k) (y : Fin k → F128) :
    (member.poly fixed data).eval y =
      (member.poly (FixedCycleCoordinates.initial admitted) data).eval
        (Spartan.columnPoint fixed.val y) := by
  obtain ⟨pre, h⟩ := fixed
  induction pre using List.reverseRecOn generalizing k with
  | nil =>
    simp only [List.length_nil, zero_add] at h
    subst k
    rw [Spartan.columnPoint_nil]
    rfl
  | append_singleton pre r ih =>
    have hpre : pre.length + (k + 1) = admitted.logT := by simp at h; omega
    have step := ih (Fin.cons r y) hpre
    erw [← CMvPolynomial.partialEvalFirst_eval, member.partialEvalFirst_poly] at step
    dsimp only
    rw [Spartan.columnPoint_append_singleton]
    exact step

/-- The final grid sum of a member reads its original polynomial at the fixed point. -/
theorem final_grid {n : ℕ} (family : Fin n → CycleMember admitted B) (data : B.Data) (i : Fin n)
    (fixed : FixedCycleCoordinates admitted 0) :
    Summand.gridSum (fun j => (family j).toSummand) ![0, 1] 0 i fixed (fun _ => data) =
      ((family i).poly (FixedCycleCoordinates.initial admitted) data).eval fixed.toPoint := by
  unfold Summand.gridSum
  rw [Fintype.sum_unique]
  change ((family i).poly fixed data).eval _ = _
  rw [eval_prefix]
  have hempty (v : Fin 0 → F128) : v = Fin.elim0 := Subsingleton.elim _ _
  rw [hempty (_ ∘ _), columnPoint_fixed]

variable (batch : MemberBatch admitted B Stmt) (lead : Fin batch.count) (input : Stmt)

/-- The weighted sum uses one copy of the same oracle data per member. -/
private abbrev members := Summand.sumOf fun i => (batch.member input i).toSummand

/-- The initial claims with their common, empty prefix. -/
private def combine : Choreo.OracleScript Unit B
    (F128 × (Fin batch.count → F128) ×
      ((i : Fin batch.count) → (batch.member input i).toSummand.Stmt admitted.logT))
    B (Batching.combineClaimsProtocolSpec (Fin batch.count → F128)) Unit Unit :=
  fun _ => Batching.combineClaims (B := B)
    (Stmt := fun k => (batch.member input k).toSummand.Stmt admitted.logT)
    (independentGenerator (Fin batch.count) F128) Unit
    fun k => (batch.claim input k, FixedCycleCoordinates.initial admitted)

/-- The compressed rounds read the diagonal copy of the oracle. -/
private def rounds : Choreo.OracleScript (F128 × (members batch input).Stmt admitted.logT)
    B (F128 × (members batch input).Stmt 0) ((members batch input).Oracle 0)
    (quinticCodec.sumcheckProtocolSpec admitted.logT) Unit Unit :=
  protocol
    input claim, oracles table
    run (members batch input).sumcheckWith ![0, 1] quinticCodec admitted.logT Unit
      using OracleMap.tuple fun _ => table

/-- The final message and check use the lead member's point and oracle. -/
private def report : Choreo.OracleScript (F128 × (members batch input).Stmt 0)
    ((members batch input).Oracle 0) batch.Out B
    (OracleProtocolSpec.message batch.Opening fun _ => OracleProtocolSpec.done) Unit Unit :=
  protocol
    input (s, (β, fixed)), oracles tables
    prover sends opening : batch.Opening :=
      batch.openingAt input (FixedCycleCoordinates.toPoint (fixed lead)) (tables lead)
    verifier checks "router cycles" :
      s = ∑ k, β k * batch.terminal input (FixedCycleCoordinates.toPoint (fixed lead)) opening k
    output batch.output input (FixedCycleCoordinates.toPoint (fixed lead)) opening,
      oracles (OracleMap.component _ lead).comp tables

/-- Fixing the public input separates the three blocks of the core. -/
private theorem blocks :
    configuredCore admitted batch lead input =
      (combine batch input ()).bind fun claim =>
        (rounds batch input claim).bind (report batch lead input) := rfl

/-- The core always returns an output built from the original statement. -/
theorem eval_output (data : B.Data)
    (tr : OracleTranscript (configuredCoreSpec admitted.logT batch.count batch.Opening)) :
    ∃ point opening, ((configuredCore admitted batch lead input).eval data tr).2.1 =
      batch.output input point opening := by
  let tail := fun _ : PFunctor.FreeM.Path (quinticCodec.sumcheckProtocolSpec admitted.logT) =>
    OracleProtocolSpec.message batch.Opening fun _ => OracleProtocolSpec.done
  let rest := fun _ : PFunctor.FreeM.Path
      (Batching.combineClaimsProtocolSpec (Fin batch.count → F128)) =>
    PFunctor.FreeM.append (quinticCodec.sumcheckProtocolSpec admitted.logT) tail
  rw [blocks, ← Generic.Transcript.append_split _ rest tr]
  erw [Choreo.eval_bind]
  dsimp only
  rw [← Generic.Transcript.append_split _ tail (Generic.Transcript.split _ rest tr).2]
  erw [Choreo.eval_bind]
  exact ⟨_, _, rfl⟩

/-- All members have the same prefix and oracle data as the lead member. -/
private def Aligned (k : ℕ) (stmt : (members batch input).Stmt k)
    (tables : ((members batch input).Oracle k).Data) : Prop :=
  (∀ i, stmt.2 i = stmt.2 lead) ∧ (∀ i, tables i = tables lead)

/-- Each round appends the same challenge to all prefixes. -/
private theorem aligned_fix {k : ℕ} (r : F128) (stmt : (members batch input).Stmt (k + 1))
    (tables : ((members batch input).Oracle (k + 1)).Data)
    (h : Aligned batch lead input (k + 1) stmt tables) :
    Aligned batch lead input k ((members batch input).fixStmt r stmt)
      (((members batch input).fixOracle r).f tables) := by
  refine ⟨fun i => Subtype.ext ?_, h.2⟩
  exact congrArg (fun l : FixedCycleCoordinates admitted (k + 1) => l.val ++ [r]) (h.1 i)

/-- With true openings, the terminal check is precisely the final Sum-check claim. -/
private theorem terminal_iff (agree : batch.TerminalAgrees) (s : F128)
    (stmt : (members batch input).Stmt 0) (tables : ((members batch input).Oracle 0).Data)
    (aligned : Aligned batch lead input 0 stmt tables) (opening : batch.Opening)
    (valid : (batch.output input (FixedCycleCoordinates.toPoint (stmt.2 lead)) opening,
      tables lead) ∈ batch.outputClaims) :
    ((s, stmt), tables) ∈ (members batch input).language ![0, 1] 0 ↔
      s = ∑ k, stmt.1 k * batch.terminal input (FixedCycleCoordinates.toPoint (stmt.2 lead))
        opening k := by
  rw [← Summand.combinedLanguage_gridSum]
  refine iff_of_eq (congrArg (s = ·) ?_)
  change (∑ k, stmt.1 k * Summand.gridSum (fun i => (batch.member input i).toSummand)
    ![0, 1] 0 k (stmt.2 k) tables) = _
  refine Finset.sum_congr rfl fun k _ => congrArg (stmt.1 k * ·) ?_
  have ht : tables = fun _ => tables lead := funext aligned.2
  conv_lhs => rw [ht, aligned.1 k]
  exact (final_grid (batch.member input) (tables lead) k (stmt.2 lead)).trans
    (agree _ _ _ _ valid k).symm

/-- The vector of true initial sums. -/
private def sums (data : B.Data) (k : Fin batch.count) :=
  Summand.gridSum (fun i => (batch.member input i).toSummand) ![0, 1] admitted.logT k
    (FixedCycleCoordinates.initial admitted) (fun _ => data)

/-- Each member's input claim must equal its grid sum. -/
private theorem input_iff (data : B.Data) :
    (input, data) ∈ batch.inputLanguage ↔ batch.claim input = sums batch input data :=
  ⟨fun h => funext fun k => (h k).symm, fun h k => (congrFun h k).symm⟩

/-- Batching computes the dot product with the vector of grid sums. -/
private theorem initial_iff (β : Fin batch.count → F128) (w : B.Data) :
    ((β ⬝ᵥ batch.claim input, β, fun _ => FixedCycleCoordinates.initial admitted), fun _ => w) ∈
      (members batch input).language ![0, 1] admitted.logT ↔
      β ⬝ᵥ batch.claim input = β ⬝ᵥ sums batch input w := by
  rw [← Summand.combinedLanguage_gridSum]
  rfl

section Completeness

variable (keep : Stmt → B.Data → Prop)

/-- The loop preserves the true sum, alignment and all claims about the unchanged data. -/
private theorem rounds_complete :
    Choreo.PerfectlyComplete (rounds batch input)
      {q | (q.1.1, fun _ => q.1.2) ∈ (members batch input).language ![0, 1] admitted.logT ∧
        Aligned batch lead input admitted.logT q.1.1.2 (fun _ => q.1.2) ∧ keep input q.1.2}
      ((members batch input).relation ![0, 1]
        (fun k x o _ => Aligned batch lead input k x o ∧ keep input (o lead)) 0) := by
  have lawful : quinticCodec.Lawful (Rule.grid ![0, 1]) :=
    (Codec.omitCoeff_lawful_iff _ _).mpr (Rule.coeffWeight_boolean_of_ne_zero (by decide))
  have complete := (members batch input).sumcheckWith_perfectlyComplete ![0, 1] quinticCodec
    lawful admitted.logT (fun k x o (_ : Unit) => Aligned batch lead input k x o ∧ keep input (o lead))
    (fun r x o _ h => ⟨aligned_fix batch lead input r x o h.1, h.2⟩)
  rintro ⟨claim, w⟩ u h obs hobs
  simp only [Choreo.jointRun, rounds, Choreo.withInputOracles, Choreo.jointRunAux_mapBundle] at hobs
  exact complete (claim, fun _ => w) u h obs hobs

/-- Honest values satisfy the terminal equation and the output claims. -/
private theorem report_complete (agree : batch.TerminalAgrees) (honest : batch.HonestOpenings)
    (out : Set (batch.Out × B.Data))
    (finish : ∀ point opening data, (batch.output input point opening, data) ∈ batch.outputClaims →
      keep input data → (batch.output input point opening, data) ∈ out) :
    Choreo.PerfectlyComplete (report batch lead input)
      ((members batch input).relation ![0, 1]
        (fun k x o _ => Aligned batch lead input k x o ∧ keep input (o lead)) 0)
      {q | q.1 ∈ out} := by
  rintro ⟨⟨s, stmt⟩, tables⟩ u ⟨claim, aligned, kept⟩ obs hobs
  have valid := honest input (FixedCycleCoordinates.toPoint (stmt.2 lead)) (tables lead)
  have equation := (terminal_iff batch lead input agree s stmt tables aligned _ valid).mp claim
  obtain ⟨β, fixed⟩ := stmt
  simp only [Choreo.jointRun, report, Choreo.withInputOracles, Choreo.jointRunAux_send,
    Choreo.liftUnif_pure, pure_bind, Choreo.jointRunAux_finish,
    simulateQ_pure, support_pure, Set.mem_singleton_iff] at hobs
  subst obs
  refine ⟨?_, finish _ _ _ valid kept⟩
  dsimp only [OracleMap.weaken, Choreo.PrefixOf.map, OracleMap.comp, OracleMap.id, Function.comp_apply]
  simp only [equation, decide_true]
  rfl

/-- The honest core preserves any extra claim about its statement and oracle data. -/
theorem complete (agree : batch.TerminalAgrees) (honest : batch.HonestOpenings)
    (out : Set (batch.Out × B.Data))
    (finish : ∀ input point opening data,
      (batch.output input point opening, data) ∈ batch.outputClaims →
      keep input data → (batch.output input point opening, data) ∈ out) :
    Choreo.PerfectlyComplete (configuredCore admitted batch lead)
      {q | q.1 ∈ batch.inputLanguage ∧ keep q.1.1 q.1.2} {q | q.1 ∈ out} := by
  rintro ⟨input, w⟩ u h obs hobs
  rw [show Choreo.jointRun (configuredCore admitted batch lead) input w u =
    Choreo.jointRun (fun _ : Unit =>
      (combine batch input ()).bind fun claim =>
        (rounds batch input claim).bind (report batch lead input)) () w u by
        unfold Choreo.jointRun
        rw [blocks]] at hobs
  have first : Choreo.PerfectlyComplete (combine batch input)
      {q | (input, q.1.2) ∈ batch.inputLanguage ∧ keep input q.1.2}
      {q | (q.1.1, fun _ => q.1.2) ∈ (members batch input).language ![0, 1] admitted.logT ∧
        Aligned batch lead input admitted.logT q.1.1.2 (fun _ => q.1.2) ∧ keep input q.1.2} := by
    rintro ⟨_, table⟩ state ⟨claims, kept⟩ result hresult
    simp only [Choreo.jointRun, combine, Batching.combineClaims, Choreo.withInputOracles,
      Choreo.jointRunAux_challenge, Choreo.jointRunAux_finish, pure_bind, simulateQ_pure,
      support_bind, support_pure, Set.mem_iUnion, Set.mem_singleton_iff, exists_prop,
      Choreo.VerifierComp.eval_monadPure] at hresult
    obtain ⟨β, -, rfl⟩ := hresult
    have eq := (input_iff batch input table).mp claims
    exact ⟨rfl, (initial_iff batch input β table).mpr (congrArg (β ⬝ᵥ ·) eq),
      ⟨fun _ => rfl, fun _ => rfl⟩, kept⟩
  exact (first.bind ((rounds_complete batch lead input keep).bind
    (report_complete batch lead input keep agree honest out (finish input)))) ((), w) u h obs hobs

end Completeness

/-- An extra predicate on the current prefix with its one-round error bound. -/
structure Pending (Stmt Data : Type) where
  /-- The claims remaining after a prefix of challenges. -/
  holds : Stmt → Data → List F128 → ℕ → Prop
  /-- One shared draw can repair a false predicate only within the quintic error. -/
  step : ∀ input data pre k, ¬ holds input data pre (k + 1) →
    Pr{let r ← $ᵗ F128}[holds input data (pre ++ [r]) k] ≤
      (((5 : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞)

variable (pending : Pending Stmt B.Data)

/-- Only aligned states are reachable. On them we require both the sum and the pending claims. -/
private def roundLanguage (k : ℕ) :
    Set ((F128 × (members batch input).Stmt k) × ((members batch input).Oracle k).Data) :=
  {q | Aligned batch lead input k q.1.2 q.2 →
    q ∈ (members batch input).language ![0, 1] k ∧
      pending.holds input (q.2 lead) (q.1.2.2 lead).val k}

/-- A false sum uses ArkLib's round bound. Otherwise the pending claims use the same draw. -/
private theorem round_sound (k : ℕ) :
    (Choreo.oracleVerifier ((members batch input).roundWith ![0, 1] quinticCodec k)).rbrSoundnessUsing
      (roundLanguage batch lead input pending (k + 1)) (roundLanguage batch lead input pending k)
      ⟨Choreo.uniformDraw quinticCodec.roundProtocolSpec⟩
      (fun _ => (((5 : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞)) := by
  apply sound_of_pointwise
  rintro ⟨⟨s, stmt⟩, tables⟩ failed
  have aligned : Aligned batch lead input (k + 1) stmt tables := by
    by_contra h
    exact failed fun ha => (h ha).elim
  by_cases claim : ((s, stmt), tables) ∈ (members batch input).language ![0, 1] (k + 1)
  · have hp : ¬ pending.holds input (tables lead) (stmt.2 lead).val (k + 1) :=
      fun h => failed fun _ => ⟨claim, h⟩
    refine RBRSoundnessTree.toRbrSoundnessUsing _ _ _ _ _ fun _ _ => .messageKeep fun msg => ?_
    refine .oracleChallenge
      (fun r => pending.holds input (tables lead) ((stmt.2 lead).val ++ [r]) k)
      (fun _ => pending.step input _ _ _ hp) fun r =>
      .done fun bad acc => bad ?_
    rw [Choreo.oracleVerifier_validAcceptance_iff] at acc
    exact (acc.2 (aligned_fix batch lead input r stmt tables aligned)).2
  · refine soundAt_of_verifier ((members batch input).roundWith_rbrSoundness ![0, 1] quinticCodec k)
      ((s, stmt), tables) claim ?_
    rintro ⟨msg, r, ⟨⟩⟩ acc
    rw [Choreo.oracleVerifier_validAcceptance_iff] at acc ⊢
    exact ⟨acc.1, (acc.2 (aligned_fix batch lead input r stmt tables aligned)).1⟩

/-- Repeat the shared-draw round over every remaining coordinate. -/
private theorem loop_sound (n : ℕ) :
    (Choreo.oracleVerifier ((members batch input).sumcheckWith ![0, 1] quinticCodec n)).rbrSoundnessUsing
      (roundLanguage batch lead input pending n) (roundLanguage batch lead input pending 0)
      ⟨Choreo.uniformDraw (quinticCodec.sumcheckProtocolSpec n)⟩ (quinticCodec.sumcheckRbrError n) := by
  refine Choreo.rbrSoundness_repeatDown (T := fun k => F128 × (members batch input).Stmt k)
    (B := (members batch input).Oracle) (W := fun _ => Unit)
    (p := fun _ => quinticCodec.roundProtocolSpec) n
    (fun k => (members batch input).roundWith ![0, 1] quinticCodec k)
    ((members batch input).sumcheckWith ![0, 1] quinticCodec 0) (roundLanguage batch lead input pending)
    _ (fun k => round_sound batch lead input pending k) ?_
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨q, o⟩ h =>
    .done fun _ acc => h ?_
  erw [Choreo.oracleVerifier_validAcceptance_iff] at acc
  exact acc.2

/-- Pull the initial round language back along the diagonal oracle map. -/
private def combinedLanguage :
    Set ((F128 × (members batch input).Stmt admitted.logT) × B.Data) :=
  {q | (q.1, fun _ => q.2) ∈ roundLanguage batch lead input pending admitted.logT}

/-- If the carried claims hold, a false claim vector requires orthogonal batching weights. -/
private theorem combine_sound :
    (Choreo.oracleVerifier (combine batch input)).rbrSoundnessUsing
      {q | (input, q.2) ∈ batch.inputLanguage ∧ pending.holds input q.2 [] admitted.logT}
      (combinedLanguage batch lead input pending)
      ⟨Choreo.uniformDraw (Batching.combineClaimsProtocolSpec (Fin batch.count → F128))⟩
      (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨u, w⟩ failed => ?_
  let good (β : Fin batch.count → F128) :=
    β ⬝ᵥ batch.claim input = β ⬝ᵥ sums batch input w ∧
      pending.holds input w [] admitted.logT
  refine .oracleChallenge good (fun _ => ?_) fun β => .done fun bad acc => bad ?_
  · change Pr{let β ← $ᵗ (Fin batch.count → F128)}[good β] ≤ _
    by_cases hp : pending.holds input w [] admitted.logT
    · have hne : batch.claim input - sums batch input w ≠ 0 := by
        intro he
        exact failed ⟨(input_iff batch input w).mpr (sub_eq_zero.mp he), hp⟩
      have bound := prob_dotProduct_independentGenerator_eq_zero _ hne
      rw [one_div] at bound
      refine (prEvent_mono _ _ _ fun β h => ?_).trans bound.le
      change β ⬝ᵥ (batch.claim input - sums batch input w) = 0
      rw [dotProduct_sub, h.1, sub_self]
    · exact (prEvent_eq_zero_of_forall_not _ _ fun _ h => hp h.2).trans_le bot_le
  · erw [Choreo.oracleVerifier_validAcceptance_iff] at acc
    have h := acc.2 ⟨fun _ => rfl, fun _ => rfl⟩
    exact ⟨(initial_iff batch input β w).mp h.1, h.2⟩

/-- The diagonal map presents exactly the copies used by the loop. -/
private theorem rounds_sound :
    (Choreo.oracleVerifier (rounds batch input)).rbrSoundnessUsing
      (combinedLanguage batch lead input pending) (roundLanguage batch lead input pending 0)
      ⟨Choreo.uniformDraw (quinticCodec.sumcheckProtocolSpec admitted.logT)⟩
      (quinticCodec.sumcheckRbrError admitted.logT) := by
  apply sound_of_pointwise
  rintro ⟨q, w⟩ failed
  refine soundAt_of_verifier (loop_sound batch lead input pending admitted.logT)
    (q, fun _ => w) failed ?_
  intro tr acc
  erw [Choreo.oracleVerifier_validAcceptance_iff] at acc ⊢
  unfold rounds Choreo.withInputOracles at acc
  erw [Choreo.eval_mapBundle] at acc
  exact acc

/-- The final check and true output claims recover the sum and the pending predicate. -/
private theorem report_sound (agree : batch.TerminalAgrees) (out : Set (batch.Out × B.Data))
    (finish : ∀ (fixed : FixedCycleCoordinates admitted 0) opening data,
      (batch.output input fixed.toPoint opening, data) ∈ out →
      (batch.output input fixed.toPoint opening, data) ∈ batch.outputClaims ∧
        pending.holds input data fixed.val 0) :
    (Choreo.oracleVerifier (report batch lead input)).rbrSoundnessUsing
      (roundLanguage batch lead input pending 0) out
      ⟨Choreo.uniformDraw (OracleProtocolSpec.message batch.Opening fun _ => OracleProtocolSpec.done)⟩
      (fun _ => 0) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _
    fun ⟨⟨s, stmt⟩, tables⟩ failed => .messageKeep fun opening => .done fun _ acc =>
      failed fun aligned => ?_
  erw [Choreo.oracleVerifier_validAcceptance_iff] at acc
  obtain ⟨valid, kept⟩ := finish (stmt.2 lead) opening (tables lead) acc.2
  exact ⟨(terminal_iff batch lead input agree s stmt tables aligned opening valid).mpr
    (of_decide_eq_true (acc.1 _ List.mem_cons_self)), kept⟩

/-- A prefix predicate can share the core challenges without increasing the round errors. -/
theorem sound (agree : batch.TerminalAgrees) (start : Set (Stmt × B.Data))
    (out : Set (batch.Out × B.Data))
    (initial : ∀ input data, (input, data) ∈ batch.inputLanguage →
      pending.holds input data [] admitted.logT → (input, data) ∈ start)
    (finish : ∀ input (fixed : FixedCycleCoordinates admitted 0) opening data,
      (batch.output input fixed.toPoint opening, data) ∈ out →
      (batch.output input fixed.toPoint opening, data) ∈ batch.outputClaims ∧
        pending.holds input data fixed.val 0) :
    (Choreo.oracleVerifier (configuredCore admitted batch lead)).rbrSoundnessUsing start out
      ⟨Choreo.uniformDraw (configuredCoreSpec admitted.logT batch.count batch.Opening)⟩
      (configuredCoreRoundError admitted.logT batch.count batch.Opening) := by
  apply sound_of_pointwise
  rintro ⟨statement, w⟩ failed
  have tail := Choreo.rbrSoundnessUsing_bind (rounds batch statement) (report batch lead statement)
    (rounds_sound batch lead statement pending)
    (report_sound batch lead statement pending agree out (finish statement))
  have full := Choreo.rbrSoundnessUsing_bind (combine batch statement)
    (fun q => (rounds batch statement q).bind (report batch lead statement))
    (combine_sound batch lead statement pending) tail
  unfold configuredCoreSpec
  simp only [Choreo.uniformDraw_append]
  refine soundAt_of_verifier full ((), w) (fun h => failed (initial _ _ h.1 h.2)) ?_
  intro tr acc
  rw [Choreo.oracleVerifier_validAcceptance_iff] at acc ⊢
  rw [blocks] at acc
  exact acc

end BinaryJoltQed.Piop.Router.Cycles.Core
