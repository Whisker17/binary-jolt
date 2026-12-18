import BinaryJoltQed.Piop.Router.Cycles.Proofs.ConfiguredCore
import BinaryJoltQed.Piop.Router.Cycles.Proofs.ConfiguredPolynomials
import BinaryJoltQed.Piop.Router.Cycles.Statements

/-!
# The configured router cycle batch and the interface record

## Main statements

* `updateOutput_keeps_record`: proof of `UpdateOutputKeepsRecord`.
* `protocol_keeps_slot_point`: proof of `ProtocolKeepsSlotPoint`.
* `updateOutput_language`: proof of `UpdateOutputLanguage`.
* `configured_protocol_keeps_slot_point`: proof of `ConfiguredProtocolKeepsSlotPoint`.
* `updateConfiguredOutput_language`: proof of `UpdateConfiguredOutputLanguage`.
* `configured_base_is_protocol`: proof of `ConfiguredBaseIsProtocol`.
* `baseNativeBatch_valid`: proof of `BaseNativeBatchValid`.
* `configured_path_error_le`: proof of `ConfiguredPathErrorLe`.
* `configured_complete`: proof of `ConfiguredComplete`.
* `configured_round_by_round_sound`: proof of `ConfiguredRoundByRoundSound`.
* `configured_knowledge_sound`: proof of `ConfiguredKnowledgeSound`.
* `configured_carries_polynomial_residuals`: proof of `ConfiguredCarriesPolynomialResiduals`.
* `configured_carries_deferred_claims`: proof of `ConfiguredCarriesDeferredClaims`.
* `configured_carries_protected_and_mirror_residuals`: proof of
  `ConfiguredCarriesProtectedAndMirrorResiduals`.
-/

namespace BinaryJoltQed.Piop.Router.Cycles

open scoped ENNReal NNReal
open Interactive Interaction PFunctor FreeM Sumcheck OracleComp
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted} {Stmt : Type}
  {phase : Option LinkPhase}

/-- Appending hosted members leaves the native points and link data unchanged. -/
private theorem hosted_contract (native : NativeConfiguration admitted oracles Stmt phase)
    (hosted : Option native.batch.Hosted) (contract : native.OutputContract)
    (input : LinkedStatement Stmt phase) (point : Fin admitted.logT → F128)
    (opening : (native.batch.withHosted admitted hosted).Opening) :
    let output := (native.batch.withHosted admitted hosted).output input point opening
    configuredSlotPoint native hosted output = (native.view input.statement).slotPoint ∧
      configuredCyclePoint native hosted output = point ∧
      native.batch.outputLinks (native.batch.nativeOut admitted hosted output) = input.links := by
  cases hosted with
  | none => exact contract input point opening
  | some hosted => exact contract input point opening.1

/-- The update keeps the earlier record, the cycle point and the opening values. -/
theorem updateOutput_keeps_record : UpdateOutputKeepsRecord := by
  exact fun _ _ _ _ => ⟨rfl, rfl, rfl⟩

/-- The updated record recovers the output and its claims when the slot points agree. -/
theorem updateOutput_language : UpdateOutputLanguage := by
  intro admitted Record view record output witness slot
  have recover : outputOfRecord view (updateOutput record output) = output := by
    simp only [outputOfRecord, updateOutput, ← slot]
  exact ⟨recover, by simp only [recordOutputLanguage, Set.mem_ofPred_eq, recover]⟩

/-- The configured update preserves the record and output claims when the slot points agree. -/
theorem updateConfiguredOutput_language : UpdateConfiguredOutputLanguage := by
  intro admitted oracles Stmt phase native hosted NativeCells HostedCells Record view project
    record output data slot
  have recover : configuredOutputOfRecord view project (updateConfiguredOutput view record output) =
      output := by
    simp only [configuredOutputOfRecord, updateConfiguredOutput, ← slot, ← view.slotPoint,
      Prod.mk.eta, Equiv.symm_apply_apply]
  refine ⟨rfl, view.cyclePoint output, view.links output, recover, ?_⟩
  simp only [configuredRecordOutputLanguage, Set.mem_ofPred_eq, recover]

/-- The configured batch at the RV64I configuration with no hosted member is `protocol`. -/
theorem configured_base_is_protocol : ConfiguredBaseIsProtocol := by
  intro admitted
  rfl

/-- The RV64I native batch reads its members and opens honestly. -/
theorem baseNativeBatch_valid : BaseNativeBatchValid := by
  intro admitted
  refine ⟨?_, fun _ _ _ => rfl, fun _ _ _ => ⟨rfl, rfl, rfl⟩⟩
  intro input point opening data valid i
  change opening = openingsAt admitted input.slotPoint point data at valid
  subst opening
  let fixed : FixedCycleCoordinates admitted 0 := ⟨List.ofFn point, by simp⟩
  have atPoint : fixed.toPoint = point := by
    funext j
    simp [fixed, FixedCycleCoordinates.toPoint]
  have terminal := (gridSum_terminal data input i fixed).symm.trans
    (Core.final_grid (fun k => routerMember (ConfiguredOracles.base admitted) input k) data i fixed)
  rw [atPoint] at terminal
  exact terminal

/-- The native output contract ensures that the configured batch keeps the input slot point. -/
theorem configured_protocol_keeps_slot_point : ConfiguredProtocolKeepsSlotPoint := by
  intro admitted oracles Stmt phase native hosted statement data transcript contract
  have core (input : LinkedStatement Stmt phase) (tr : OracleTranscript
      (configuredCoreSpec admitted.logT (native.batch.withHosted admitted hosted).count
        (native.batch.withHosted admitted hosted).Opening)) :
      configuredSlotPoint native hosted
        (((configuredCore admitted (native.batch.withHosted admitted hosted)
          (native.batch.firstRouter admitted hosted) input).eval data tr).2.1) =
        (native.view input.statement).slotPoint := by
    obtain ⟨point, opening, h⟩ := Core.eval_output (native.batch.withHosted admitted hosted)
      (native.batch.firstRouter admitted hosted) input data tr
    rw [h]
    exact (hosted_contract native hosted contract input point opening).1
  cases phase with
  | none => exact core statement transcript
  | some phase =>
    let tail := fun _ : Path (linkPhaseSpec phase) =>
      configuredCoreSpec admitted.logT (native.batch.withHosted admitted hosted).count
        (native.batch.withHosted admitted hosted).Opening
    rw [configuredProtocol, ← Generic.Transcript.append_split _ tail transcript]
    dsimp only [Choreo.withInputOracles]
    erw [Choreo.eval_bind]
    generalize (Generic.Transcript.split _ tail transcript).1 = linkTr
    obtain ⟨draws, targets, ⟨⟩⟩ := linkTr
    exact core (LinkedInput.mk statement draws targets) _

/-- Every transcript gives an output with the input slot point. -/
theorem protocol_keeps_slot_point : ProtocolKeepsSlotPoint := by
  intro admitted input witness transcript
  rw [← configured_base_is_protocol]
  exact configured_protocol_keeps_slot_point admitted _ _ none (NativeConfiguration.base admitted)
    none input witness transcript (baseNativeBatch_valid admitted).2.2

/-- The errors along any execution of the configured batch sum to at most the link error plus
$(1 + 5t)/2^{128}$. -/
theorem configured_path_error_le : ConfiguredPathErrorLe := by
  intro logCycles linkError phase count Opening path
  have core (tr : Path (configuredCoreSpec logCycles count Opening)) :
      ∑ node ∈ challengeNodesOn oracleRoles (configuredCoreSpec logCycles count Opening) tr,
        configuredCoreRoundError logCycles count Opening node ≤
          (1 + 5 * (logCycles : ℝ≥0∞)) / (2 : ℝ≥0∞) ^ 128 := by
    have batch (p : Path (Batching.combineClaimsProtocolSpec (Fin count → F128))) :
        ∑ _ ∈ challengeNodesOn oracleRoles (Batching.combineClaimsProtocolSpec (Fin count → F128))
          p, (Fintype.card F128 : ℝ≥0∞)⁻¹ = (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
      obtain ⟨_, ⟨⟩⟩ := p
      rw [sum_challengeNodesOn_receiver (h := rfl), challengeNodesOn_pure, Finset.sum_empty, add_zero]
    simp only [configuredCoreRoundError, sum_challengeNodesOn_combineDraw, batch,
      Finset.sum_const_zero, add_zero]
    refine (add_le_add le_rfl
      (quinticCodec.sum_challengeNodesOn_sumcheckRbrError_le logCycles _)).trans_eq ?_
    rw [ENNReal.coe_div (by simp : (Fintype.card F128 : ℝ≥0) ≠ 0), ENNReal.coe_natCast,
      field_card_eq_two_pow_128]
    push_cast
    simp only [div_eq_mul_inv]
    ring_nf
  cases phase with
  | none => exact (core path).trans (le_add_self)
  | some phase =>
    erw [configuredRoundError, sum_challengeNodesOn_combineDraw]
    refine add_le_add ?_ (core _)
    obtain ⟨_, _, ⟨⟩⟩ := (Path.split (linkPhaseSpec phase)
      (fun _ => configuredCoreSpec logCycles count Opening) path).1
    rw [sum_challengeNodesOn_receiver (h := rfl), sum_challengeNodesOn_sender (h := rfl),
      challengeNodesOn_pure, Finset.sum_empty, add_zero]

/-- The configured batch is complete with error zero. -/
theorem configured_complete : ConfiguredComplete := by
  intro admitted oracles Stmt phase native hosted oracle agree honest contract
  apply Choreo.PerfectlyComplete.completeness
  have core : Choreo.PerfectlyComplete
      (configuredCore admitted (native.batch.withHosted admitted hosted)
        (native.batch.firstRouter admitted hosted))
      {q | q.1 ∈ configuredCoreInputLanguage native hosted}
      {q | q.1 ∈ configuredOutputLanguage native hosted} := by
    refine Core.complete _ _ (fun input data =>
      native.pendingLinks (native.view input.statement).slotPoint input.links data)
      agree honest _ ?_
    intro input point opening data valid kept
    obtain ⟨slot, _, links⟩ := hosted_contract native hosted contract input point opening
    refine ⟨valid, ?_⟩
    rw [slot, links]
    exact kept
  cases phase with
  | none => exact core
  | some phase =>
    have link : Choreo.PerfectlyComplete (linkPhase admitted phase native)
        {q | q.1 ∈ configuredInputLanguage (some phase) native hosted}
        {q | q.1 ∈ configuredCoreInputLanguage native hosted} := by
      rintro ⟨statement, data⟩ u ⟨_, targets⟩ obs hobs
      simp only [Choreo.jointRun, linkPhase, Choreo.withInputOracles,
        Choreo.jointRunAux_challenge, Choreo.jointRunAux_send, Choreo.liftUnif_pure,
        Choreo.jointRunAux_finish, simulateQ_pure] at hobs
      erw [support_bind] at hobs
      obtain ⟨draws, -, h⟩ := Set.mem_iUnion₂.mp hobs
      erw [support_pure, Set.mem_singleton_iff] at h
      subst obs
      exact ⟨rfl, targets draws⟩
    exact link.bind core

section Polynomials

variable {ι : Type} (native : NativeConfiguration admitted oracles Stmt phase)
  (hosted : Option native.batch.Hosted)
  (residual : ι → (Fin 17 → F128) → oracles.bundle.Data → ConfiguredResidual phase admitted.logT)
  (carried : (Fin 17 → F128) → oracles.bundle.Data → Prop)

/-- After the link draws the residuals must vanish as polynomials in the cycles. -/
private def afterLinks : Set (LinkedStatement Stmt phase × oracles.bundle.Data) :=
  {q | q ∈ configuredCoreInputLanguage native hosted ∧
    carried (native.view q.1.statement).slotPoint q.2 ∧
    ∀ i, restrictLinks (residual i (native.view q.1.statement).slotPoint q.2) q.1.links = 0}

/-- Record-side claims and the extra slot claim stay fixed while each cycle draw binds a variable. -/
private noncomputable def pendingPolynomials
    (degree : ∀ i x data j, (residual i x data).degreeOf (.inr j) ≤ 2) :
    Core.Pending (LinkedStatement Stmt phase) oracles.bundle.Data where
  holds input data pre k :=
    let x := (native.view input.statement).slotPoint
    (native.pendingLinks x input.links data ∧ carried x data) ∧
      ∀ i, Residual.Vanishes (restrictLinks (residual i x data) input.links) pre k
  step := by
    intro input data pre k failed
    let x := (native.view input.statement).slotPoint
    by_cases kept : native.pendingLinks x input.links data ∧ carried x data
    · obtain ⟨i, hi⟩ := not_forall.mp (fun h => failed ⟨kept, h⟩)
      have bound := Residual.step (restrictLinks (residual i x data) input.links)
        (fun j => (Residual.degree_restrict _ _ j).trans (degree i x data j)) pre k hi
      exact (prEvent_mono _ _ _ fun _ h => h.2 i).trans bound
    · exact (prEvent_eq_zero_of_forall_not _ _ fun _ h => kept h.1).trans_le bot_le

/-- The core carries the restricted polynomials from the link phase to its own cycle point. -/
private theorem core_polynomials
    (agree : (native.batch.withHosted admitted hosted).TerminalAgrees)
    (contract : native.OutputContract)
    (degree : ∀ i x data j, (residual i x data).degreeOf (.inr j) ≤ 2) :
    (Choreo.oracleVerifier (configuredCore admitted (native.batch.withHosted admitted hosted)
      (native.batch.firstRouter admitted hosted))).rbrSoundnessUsing
      (afterLinks native hosted residual carried)
      (configuredPolynomialOutputLanguage native hosted residual carried)
      ⟨Choreo.uniformDraw (configuredCoreSpec admitted.logT
        (native.batch.withHosted admitted hosted).count
        (native.batch.withHosted admitted hosted).Opening)⟩
      (configuredCoreRoundError admitted.logT (native.batch.withHosted admitted hosted).count
        (native.batch.withHosted admitted hosted).Opening) := by
  refine Core.sound _ _ (pendingPolynomials native residual carried degree) agree _ _ ?_ ?_
  · rintro input data valid ⟨⟨links, kept⟩, vanish⟩
    refine ⟨⟨valid, links⟩, kept, fun i => Residual.initial _ ?_ (vanish i)⟩
    exact fun j => (Residual.degree_restrict _ _ j).trans (degree i _ _ j)
  · rintro input fixed opening data ⟨⟨valid, linked⟩, kept, vanish⟩
    obtain ⟨slot, point, links⟩ := hosted_contract native hosted contract input fixed.toPoint opening
    dsimp only at linked kept vanish
    rw [slot, links] at linked
    rw [slot] at kept
    rw [slot, links, point] at vanish
    refine ⟨valid, ⟨linked, kept⟩, fun i y => ?_⟩
    rw [show y = Fin.elim0 from Subsingleton.elim _ _, columnPoint_fixed]
    exact vanish i

end Polynomials

/-- For a true family input, a failed residual must vanish at the link draws before any target. -/
private theorem link_polynomials {ι : Type} (phase : LinkPhase)
    (native : NativeConfiguration admitted oracles Stmt (some phase))
    (hosted : Option native.batch.Hosted) (linkError : ℝ≥0∞)
    (residual : ι → (Fin 17 → F128) → oracles.bundle.Data →
      ConfiguredResidual (some phase) admitted.logT)
    (carried : (Fin 17 → F128) → oracles.bundle.Data → Prop)
    (sound : LinkPhaseSound linkError (some phase) native hosted)
    (budget : ∀ i x data, ((∑ j, (residual i x data).degreeOf (.inl j) : ℕ) : ℝ≥0∞) /
        (Fintype.card F128 : ℝ≥0∞) ≤ linkError) :
    (Choreo.oracleVerifier (linkPhase admitted phase native)).rbrSoundnessUsing
      (configuredPolynomialInputLanguage (some phase) native hosted residual carried)
      (afterLinks native hosted residual carried)
      ⟨Choreo.uniformDraw (linkPhaseSpec phase)⟩ (fun _ => linkError) := by
  apply sound_of_pointwise
  rintro ⟨statement, data⟩ failed
  by_cases valid : (statement, data) ∈ configuredInputLanguage (some phase) native hosted
  · let x := (native.view statement).slotPoint
    let good (r : Fin phase.draws → F128) :=
      carried x data ∧ ∀ i, Residual.restrict (residual i x data) r = 0
    refine RBRSoundnessTree.toRbrSoundnessUsing _ _ _ _ _ fun _ _ =>
      .oracleChallenge good (fun _ => ?_) fun r => .messageKeep fun targets =>
        .done fun bad acc => bad ?_
    · change Pr{let r ← $ᵗ (Fin phase.draws → F128)}[good r] ≤ linkError
      by_cases kept : carried x data
      · obtain ⟨i, hi⟩ := not_forall.mp (fun h => failed ⟨valid, kept, h⟩)
        have bound := (Residual.prob_restrict (residual i x data) hi).trans (budget i x data)
        exact (prEvent_mono _ _ _ fun _ h => h.2 i).trans bound
      · exact (prEvent_eq_zero_of_forall_not _ _ fun _ h => kept h.1).trans_le bot_le
    · erw [Choreo.oracleVerifier_validAcceptance_iff] at acc
      exact acc.2.2
  · rw [LinkPhaseSound] at sound
    refine soundAt_of_verifier sound (statement, data) valid ?_
    intro tr acc
    rw [Choreo.oracleVerifier_validAcceptance_iff] at acc ⊢
    exact ⟨acc.1, acc.2.1⟩

/-- The configured batch binds each polynomial residual at its link draws and cycle point,
with the link degree covered by the link error and individual cycle degree at most two. -/
theorem configured_carries_polynomial_residuals : ConfiguredCarriesPolynomialResiduals := by
  intro admitted oracles Stmt phase native hosted linkError ι residual carried agree contract
    linkSound degree budget
  have core := core_polynomials native hosted residual carried agree contract degree
  cases phase with
  | none =>
    apply sound_of_pointwise
    rintro ⟨statement, data⟩ failed
    refine soundAt_of_verifier core (statement, data) ?_ (fun _ acc => acc)
    rintro ⟨claims, kept, vanish⟩
    exact failed ⟨claims, kept, fun i => Residual.empty_restrict _ (vanish i)⟩
  | some phase =>
    have link := link_polynomials phase native hosted linkError residual carried linkSound budget
    have full := Choreo.rbrSoundnessUsing_bind (linkPhase admitted phase native)
      (configuredCore admitted (native.batch.withHosted admitted hosted)
        (native.batch.firstRouter admitted hosted)) link core
    refine (Choreo.rbrSoundness_iff_uniformDraw _ _ _ _).2 ?_
    erw [Choreo.uniformDraw_append (linkPhaseSpec phase) (fun _ =>
      configuredCoreSpec admitted.logT (native.batch.withHosted admitted hosted).count
        (native.batch.withHosted admitted hosted).Opening)]
    exact full

section Tables

open MvPolynomial

/-- A table residual is a multilinear polynomial independent of all link variables. -/
private noncomputable def tablePolynomial (phase : Option LinkPhase) {n : ℕ}
    (table : Fin (2 ^ n) → F128) : ConfiguredResidual phase n :=
  rename Sum.inr (MLE' table)

/-- A table residual has degree zero in every link draw. -/
private theorem table_link_degree {n : ℕ} (table : Fin (2 ^ n) → F128)
    (j : Fin (linkDrawCount phase)) :
    (tablePolynomial phase table).degreeOf (.inl j) = 0 := by
  by_contra h
  obtain ⟨_, _, he⟩ := mem_vars_rename _ _ (mem_vars_iff_degreeOf_ne_zero.mpr h)
  cases he

/-- Vanishing of the multilinear polynomial is equivalent to vanishing of the table. -/
private theorem table_zero (phase : Option LinkPhase) {n : ℕ} (table : Fin (2 ^ n) → F128) :
    tablePolynomial phase table = 0 ↔ ∀ j, table j = 0 := by
  rw [tablePolynomial, rename_eq_zero_iff_of_injective _ Sum.inr_injective, MLE', MLE_eq_zero_iff]
  exact (finFunctionFinEquiv.surjective.forall (p := fun j => table j = 0)).symm

/-- At any link draws, evaluating this polynomial gives the catalogue's multilinear extension. -/
private theorem table_eval {n : ℕ} (table : Fin (2 ^ n) → F128)
    (links : LinkData phase) (point : Fin n → F128) :
    eval point (restrictLinks (tablePolynomial phase table) links) =
      Protocol.EvalContext.mleAt point table := by
  rw [tablePolynomial, restrictLinks, bind₁_rename]
  change eval point (bind₁ X (MLE' table)) = _
  rw [bind₁_X_left, AlgHom.id_apply, ← CompPoly.CMlPolynomialEval.eval_ofFn_eq_MvPolynomial_MLE',
    eval_table_eq_mleAt]

end Tables

/-- The configured batch carries deferred residuals and claims about $x$, binding the residuals at
its $r_3$. -/
theorem configured_carries_deferred_claims : ConfiguredCarriesDeferredClaims := by
  intro admitted oracles Stmt phase native hosted linkError ι residual carried agree contract sound
  have poly := configured_carries_polynomial_residuals admitted oracles Stmt phase native hosted
    linkError (fun i x data => tablePolynomial phase (residual i x data)) carried
    agree contract sound (by
      intro i x data j
      rw [tablePolynomial, MvPolynomial.degreeOf_rename_of_injective Sum.inr_injective]
      exact (MvPolynomial.MLE_degreeOf _ j).trans one_le_two)
    (by intros; simp [table_link_degree])
  simpa only [configuredPolynomialInputLanguage, configuredPolynomialOutputLanguage,
    table_zero, table_eval, configuredCarriedInputLanguage, configuredCarriedOutputLanguage]
    using poly

/-- The configured batch carries the certified protected-write and mirror residuals with any
supplied family. -/
theorem configured_carries_protected_and_mirror_residuals :
    ConfiguredCarriesProtectedAndMirrorResiduals := by
  intro admitted oracles Stmt phase native hosted linkError ι supplied carried agree contract
    linkSound residual
  exact configured_carries_deferred_claims admitted oracles Stmt phase native hosted linkError
    residual carried agree contract linkSound

/-- The configured batch is round-by-round sound with the errors of `configuredRoundError`. -/
theorem configured_round_by_round_sound : ConfiguredRoundByRoundSound := by
  intro admitted oracles Stmt phase native hosted linkError agree contract linkSound
  have sound := configured_carries_polynomial_residuals admitted oracles Stmt phase native hosted
    linkError (ι := Empty) (fun i => nomatch i) (fun _ _ => True) agree contract linkSound
    (fun i => nomatch i) (fun i => nomatch i)
  simpa [configuredPolynomialInputLanguage, configuredPolynomialOutputLanguage] using sound

/-- The configured batch is round-by-round knowledge sound with an empty auxiliary witness. -/
theorem configured_knowledge_sound : ConfiguredKnowledgeSound := by
  intro admitted oracles Stmt phase native hosted linkError agree contract linkSound
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (configured_round_by_round_sound admitted oracles Stmt phase native hosted linkError
      agree contract linkSound)

end BinaryJoltQed.Piop.Router.Cycles
