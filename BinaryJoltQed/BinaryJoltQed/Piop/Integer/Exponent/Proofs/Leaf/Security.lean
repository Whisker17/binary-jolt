import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Leaf.Equations

/-!
# Soundness and completeness of the leaf opening and source split

The leaf check reduces the opening and parity equations to source claims with soundness error
at most $2^{-128}$ for the coefficient draw.
-/

namespace BinaryJoltQed.Piop.Integer.ExponentModel

open scoped ENNReal Interactive.Choreo.ProtocolNotation
open Interactive Interaction OracleComp Choreo

local notation "F" => BF128Ghash.ConcreteBF128Ghash

/-- A vector message, even when omitted, cannot repair a false deterministic check. -/
private def splitTree (n : ℕ) (state : Prop)
    (accepts : OracleTranscript (PFunctor.FreeM.append (fieldValuesProtocolSpec n)
      fun _ => OracleProtocolSpec.done) → Prop)
    (draw : QueryImpl (challengeSpec oracleRoles (PFunctor.FreeM.append (fieldValuesProtocolSpec n)
      fun _ => OracleProtocolSpec.done)) ProbComp)
    (err : ChallengeNode oracleRoles (PFunctor.FreeM.append (fieldValuesProtocolSpec n)
      fun _ => OracleProtocolSpec.done) → ℝ≥0∞)
    (h : ∀ tr, accepts tr → state) :
    RBRSoundnessTree oracleRoles _ state accepts draw err := by
  cases n with
  | zero => exact .done fun hn ha => hn (h ⟨⟩ ha)
  | succ n => exact .messageKeep fun z => .done fun hn ha => hn (h ⟨z, ⟨⟩⟩ ha)

/-- A vector message always returns the same bundle. -/
private theorem send_keeps {B : OracleBundle} {X : Type} (n : ℕ)
    (honest : B.Data → Fin n → F) (x : X) (d : B.Data)
    (tr : OracleTranscript (fieldValuesProtocolSpec n)) :
    ((sendFieldValues _ B n honest x).eval d tr).1 = [] ∧
    ((sendFieldValues _ B n honest x).eval d tr).2.2 = d := by
  cases n <;> exact ⟨rfl, rfl⟩

/-- Sending the honest vector preserves an arbitrary predicate on the input data. -/
theorem send_complete {B : OracleBundle} {X : Type} (n : ℕ)
    (honest : B.Data → Fin n → F) (good : B.Data → Prop) :
    PerfectlyComplete (sendFieldValues X B n honest)
      {input | good input.1.2} {output | good output.1.2 ∧ output.1.1 = honest output.1.2} := by
  rintro ⟨x, d⟩ w h obs ho
  cases n with
  | zero =>
    simp only [jointRun, fieldValuesProtocolSpec, sendFieldValues, withInputOracles, jointRunAux_finish] at ho
    obtain rfl := OracleComp.eq_of_mem_support_pure _ ho
    exact ⟨rfl, h, Subsingleton.elim _ _⟩
  | succ n =>
    simp only [jointRun, fieldValuesProtocolSpec, sendFieldValues, withInputOracles, jointRunAux_send,
      jointRunAux_finish, liftUnif_pure, pure_bind, simulateQ_pure] at ho
    obtain rfl := OracleComp.eq_of_mem_support_pure _ ho
    exact ⟨rfl, h, rfl⟩

variable (s : LeafSources) (sch : ExponentSchedule s.system.logBits) {q : ℕ}
  (p : Fin s.system.logBits → ZMod q) (v : Fin (2 ^ sch.columnLog sch.terminal) → Word)
  (a : Option (AdvicePlacement s))

/-- Opening the leaves, combining the equations and binding the source splits. -/
noncomputable def leafScript :
    OracleScript (LayerState sch sch.layerCount) (exponentOracles s sch)
      (ExponentClaims s sch) (exponentOracles s sch) (leafProtocolSpec sch s) :=
  protocol
    input leafState, oracles leafTables
    prover sends leaves : Fin sch.slotCount → F := fun slot =>
      sch.honestLeafValue p (frontTables s sch leafTables) leafState.point slot
    verifier checks "leaf claim" : sch.leafClaim leafState.point leaves = leafState.claim
    verifier sends challenge coefficients : Fin sch.equationCount → F
    run bindSplits s sch (sch.tableWeight p leafState.point coefficients)
      (splitTarget s (sch.tableWeight p leafState.point coefficients)
        (sch.combinedValue leafState.point coefficients leaves v))

/-- A successful split with true pieces forces the batched equation. -/
private theorem split_sound (state : LayerState sch sch.layerCount)
    (d : (exponentOracles s sch).Data) (w : ℕ → ℕ → F) (value : F)
    (tr : OracleTranscript (splitValuesProtocolSpec sch s)) :
    let ev := (bindSplits s sch w (splitTarget s w value) state).eval d tr
    (∀ check ∈ ev.1, check.holds = true) → ev.2 ∈ outputLanguage s sch a →
      weightedTotal sch (entries s sch a d) w = value := by
  unfold bindSplits
  rw [← Generic.Transcript.append_split (fieldValuesProtocolSpec (splitArity sch s))
    (fun _ => OracleProtocolSpec.done) tr, eval_bind]
  dsimp only
  rw [(send_keeps _ _ _ _ _).1, (send_keeps _ _ _ _ _).2, List.nil_append]
  intro checks hout
  let sent := ((sendFieldValues (LayerState sch sch.layerCount) (exponentOracles s sch)
    (splitArity sch s) (fun data i => pointAt (honestSplits s sch w
      (configuredData s sch sch.hasAuxiliary data)
      (auxiliaryData s sch sch.hasAuxiliary data)) i) state).eval d
        (Generic.Transcript.split (fieldValuesProtocolSpec (splitArity sch s))
          (fun _ => OracleProtocolSpec.done) tr).1).2.1
  let z := boundValues s sch (splitTarget s w value) sent
  have he : ∑ i, z i = splitTarget s w value :=
    of_decide_eq_true (checks _ List.mem_cons_self)
  exact add_right_cancel ((splits_total s sch a d w z hout).symm.trans he)

/-- Correct batched equations produce honest values for every split, including a single piece. -/
private theorem split_complete (w : ℕ → ℕ → F) (value : F) :
    PerfectlyComplete (bindSplits s sch w (splitTarget s w value))
      {input | weightedTotal sch (entries s sch none input.1.2) w = value}
      {output | output.1 ∈ exponentClaimsLanguage s sch} := by
  unfold bindSplits
  apply PerfectlyComplete.bind (send_complete _ _ (fun d =>
    weightedTotal sch (entries s sch none d) w = value))
  rintro ⟨sent, d⟩ u ⟨he, hs⟩ obs ho
  let z := honestSplits s sch w (configuredData s sch sch.hasAuxiliary d)
    (auxiliaryData s sch sch.hasAuxiliary d)
  have htrue : (exponentClaims s sch w z, d) ∈ outputLanguage s sch none :=
    honestSplits_hold s sch d w
  have ht := splits_total s sch none d w z htrue
  change weightedTotal sch (entries s sch none d) w = value at he
  rw [he] at ht
  have hb : boundValues s sch (splitTarget s w value) sent = z := by
    change sent = (fun i : Fin (splitArity sch s) => pointAt z i) at hs
    rw [hs, boundValues_eq s sch _ z ht]
  simp only [jointRun, withInputOracles, jointRunAux_finish,
    support_pure, Set.mem_singleton_iff] at ho
  subst obs
  simp only [hb, ht, decide_true]
  exact ⟨rfl, htrue⟩

/-- The leaf claim is correct and every parity equation holds at the same point. -/
def leafLanguage : Set (LayerState sch sch.layerCount × (exponentOracles s sch).Data) :=
  {input | input.1.claim = sch.leafClaim input.1.point (fun k =>
    honestLeafValue sch p (entries s sch a input.2) input.1.point k) ∧
      ParityAt sch p (entries s sch a input.2) v input.1.point}

/-- A checked false leaf state produces a nonzero error vector before the draw. -/
private theorem vector_ne (state : LayerState sch sch.layerCount) (d : (exponentOracles s sch).Data)
    (leaves : Fin sch.slotCount → F) (hfalse : (state, d) ∉ leafLanguage s sch p v a)
    (hcheck : sch.leafClaim state.point leaves = state.claim) :
    discrepancyVector sch (fun k =>
      honestLeafValue sch p (entries s sch a d) state.point k + pointAt leaves k)
      (parityError sch p (entries s sch a d) v state.point) ≠ 0 := by
  intro hz
  have he := discrepancyVector_zero sch _ _ hz
  apply hfalse
  refine ⟨hcheck.symm.trans (congrArg (sch.leafClaim state.point) ?_), he.2⟩
  funext i
  have h := he.1 i i.isLt
  simp only [pointAt, i.isLt, ↓reduceDIte] at h
  exact add_left_cancel ((BF128Ghash.add_self_cancel _).trans h.symm).symm

/-- Once the leaf check holds, acceptance requires a collision in the linear combination. -/
noncomputable def leaf_tree (state : LayerState sch sch.layerCount) (d : (exponentOracles s sch).Data)
    (hfalse : (state, d) ∉ leafLanguage s sch p v a) :
    RBRSoundnessTree oracleRoles (leafProtocolSpec sch s) False
      (fun tr => (oracleVerifier (leafScript s sch p v)).validAcceptance (state, d) tr
        (outputLanguage s sch a))
      ⟨uniformDraw (leafProtocolSpec sch s)⟩ (leafRoundError sch s) := by
  refine .messageKeep fun leaves => ?_
  let t := entries s sch a d
  let err := discrepancyVector sch (fun k =>
    honestLeafValue sch p t state.point k + pointAt leaves k) (parityError sch p t v state.point)
  let event := fun c : Fin sch.equationCount → F =>
    sch.leafClaim state.point leaves = state.claim ∧ (∑ i, err i * c i) = 0
  refine .oracleChallenge event (fun _ => ?_) fun c =>
    splitTree (splitArity sch s) _ _ _ _ ?_
  · change Pr{let c ← $ᵗ (Fin sch.equationCount → F)}[event c] ≤ fieldAtom
    by_cases hcheck : sch.leafClaim state.point leaves = state.claim
    · have hn := vector_ne s sch p v a state d leaves hfalse hcheck
      exact (prEvent_mono _ _ _ (fun _ h => h.2)).trans (discrepancyVector_collision sch err hn).le
    · simp [event, hcheck]
  · intro tr ha
    have h := (oracleVerifier_validAcceptance_iff (leafScript s sch p v) state d
      ⟨leaves, c, tr⟩ (outputLanguage s sch a)).mp ha
    refine ⟨of_decide_eq_true (h.1 _ List.mem_cons_self), ?_⟩
    have he := split_sound s sch a state d (sch.tableWeight p state.point c)
      (sch.combinedValue state.point c leaves v) tr (fun chk hm =>
        h.1 chk (List.mem_cons_of_mem _ hm)) h.2
    exact (combined_discrepancy sch p t v state.point c leaves).trans
      (by rw [he, BF128Ghash.add_self_cancel])

/-- Each coefficient draw costs one field atom for both logical and physical reads. -/
theorem leaf_sound :
    (oracleVerifier (leafScript s sch p v)).rbrSoundnessUsing (leafLanguage s sch p v a)
      (outputLanguage s sch a) ⟨uniformDraw (leafProtocolSpec sch s)⟩ (leafRoundError sch s) :=
  RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨state, d⟩ =>
    leaf_tree s sch p v a state d

/-- The honest leaf opening and parity equations give true claims for every coefficient draw. -/
theorem leaf_complete :
    PerfectlyComplete (leafScript s sch p v)
      {input | input.1 ∈ leafLanguage s sch p v none}
      {output | output.1 ∈ exponentClaimsLanguage s sch} := by
  rintro ⟨state, d⟩ u ⟨hclaim, hpar⟩ obs ho
  let leaves : Fin sch.slotCount → F :=
    fun k => sch.honestLeafValue p (frontTables s sch d) state.point k
  have hc : sch.leafClaim state.point leaves = state.claim := hclaim.symm
  simp only [jointRun, leafScript, withInputOracles] at ho
  rw [jointRunAux_send, liftUnif_pure, pure_bind] at ho
  dsimp only at ho
  rw [jointRunAux_check, jointRunAux_challenge] at ho
  simp only [support_bind, support_simulateQ_liftChalMessage, support_simulateQ_liftChalChallenge,
    support_pure, Set.mem_iUnion, Set.mem_singleton_iff, exists_prop] at ho
  obtain ⟨_, ⟨c, -, tail, htail, rfl⟩, rfl⟩ := ho
  have hw := combined_honest sch p (entries s sch none d) v state.point c hpar
  have hdec : decide (sch.leafClaim state.point leaves = state.claim) = true := decide_eq_true hc
  erw [hdec] at htail
  exact split_complete s sch (sch.tableWeight p state.point c)
    (sch.combinedValue state.point c leaves v) (state, d) u hw tail htail

end BinaryJoltQed.Piop.Integer.ExponentModel
