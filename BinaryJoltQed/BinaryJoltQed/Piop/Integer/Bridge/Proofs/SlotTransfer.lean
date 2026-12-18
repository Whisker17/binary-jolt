import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Replay
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.SoundnessTree
import BinaryJoltQed.Piop.Router.Slots.Proofs.Gathers
import BinaryJoltQed.Piop.Integer.Bridge.Statements

/-!
# Transport of the configured slot verifier to the full oracle bundle

Simulating the registered slot transcript on the native trace transfers the router's soundness
bound while retaining both committed tables.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge.SlotProofs

open Verifier.Transcript Interactive Interaction Hosted Router.Slots PFunctor Sumcheck Sumcheck.Impl.Representation
open scoped ENNReal

variable {O B : OracleBundle}

/-- For a fixed transcript, the checks, claim and draws do not depend on the symbolic input. -/
private lemma scheduled {bound n : ℕ} {d : ℕ → ℕ} (initial : F128) (acc : List F128)
    (tr : OracleTranscript (scheduledSumcheckProtocolSpec bound d n)) :
    ∃ checks final draws, ∀ (O : OracleBundle) (data : O.Data)
        (s : (symbolicSummand O bound).Stmt n), ∃ y : (symbolicSummand O bound).Stmt 0,
      (scheduledSumcheck (symbolicSummand O bound).recordChallenges d n Unit
        (initial, s, acc)).eval data tr = (checks, (final, y, draws), data) := by
  induction n generalizing initial acc with
  | zero => exact ⟨[], initial, acc, fun _ _ s => ⟨s, rfl⟩⟩
  | succ n ih =>
    rcases tr with ⟨msg, r, rest⟩
    let g := (scheduledCodec bound (d n)).decode (Rule.grid ![(0 : F128), 1]) initial msg
    obtain ⟨cs, y, xs, h⟩ := ih (evaluate F128 bound g r) (acc ++ [show F128 from r]) rest
    refine ⟨[⟨"sum", decide (∑ i : Fin 2, evaluate F128 bound g (![(0 : F128), 1] i) =
      initial)⟩] ++ cs, y, xs, fun O data s => ?_⟩
    let m := (symbolicSummand O bound).recordChallenges
    have step := Choreo.eval_bind (m.roundWith ![0,1] (scheduledCodec bound (d n))
      n Unit (initial, s, acc)) (scheduledSumcheck m d n Unit) data ⟨msg, r, ⟨⟩⟩ rest
    erw [Summand.eval_roundWith, Summand.eval_round] at step
    obtain ⟨z, hz⟩ := h O data ((symbolicSummand O bound).fixStmt r s)
    refine ⟨z, step.trans ?_⟩
    dsimp only
    erw [hz]
    rfl

/-- For fixed public claims only the native terminal function affects prefix verification. -/
private lemma prefix_eval {s : NativeShape} {ms : List MemberShape}
    (a : NativePart O s) (b : NativePart B s) (ha : HostedMembers O ms) (hb : HostedMembers B ms)
    (term : a.term = b.term) (exit : ℕ) (x) (u : O.Data) (v : B.Data)
    (tr : OracleTranscript (prefixProtocolSpec s ms exit)) :
    ∃ cs out, (prefixProtocol a ha exit x).eval u tr = (cs, out, u) ∧
      (prefixProtocol b hb exit x).eval v tr = (cs, out, v) := by
  let last := OracleProtocolSpec.message (Fin s.valueCount → F128) fun _ => OracleProtocolSpec.done
  let tail := FreeM.append (prefixTailProtocolSpec s exit) fun _ => last
  let body := FreeM.append (prefixHeadProtocolSpec s ms exit) fun _ =>
    OracleProtocolSpec.message F128 fun _ => tail
  rw [← Generic.Transcript.append_split
    (Batching.combineClaimsProtocolSpec (Fin (s.claimCount + ms.length) → F128)) (fun _ => body) tr]
  generalize Generic.Transcript.split _ _ tr = parts
  rcases parts with ⟨⟨w, ⟨⟩⟩, rest⟩
  rw [← Generic.Transcript.append_split (prefixHeadProtocolSpec s ms exit)
    (fun _ => OracleProtocolSpec.message F128 fun _ => tail) rest]
  generalize Generic.Transcript.split _ _ rest = parts
  rcases parts with ⟨head, val, rest⟩
  rw [← Generic.Transcript.append_split (prefixTailProtocolSpec s exit) (fun _ => last) rest]
  generalize Generic.Transcript.split _ _ rest = parts
  rcases parts with ⟨tailTr, values, ⟨⟩⟩
  obtain ⟨cs, pre, xs, hh⟩ := scheduled (w ⬝ᵥ x) [] head
  obtain ⟨ds, final, ys, ht⟩ := scheduled val [] tailTr
  have run {A : OracleBundle} (m : NativePart A s) (ms' : HostedMembers A ms) (data : A.Data) :=
    hh A data (fun d => boundedInput _ (prefixHeadPolynomial m ms' exit w d))
  have finish {A : OracleBundle} (m : NativePart A s) (data : A.Data) :=
    ht A data (fun d => boundedInput _ (prefixTailPolynomial m ms exit w
      (pointOfChallenges exit xs) d))
  obtain ⟨_, h₁⟩ := run a ha u
  obtain ⟨_, h₂⟩ := run b hb v
  obtain ⟨_, h₃⟩ := finish a u
  obtain ⟨_, h₄⟩ := finish b v
  unfold prefixProtocol
  erw [Choreo.eval_bind, Choreo.eval_bind, Batching.eval_combineClaims, Batching.eval_combineClaims]
  dsimp only [CoreDefinitions.independentGenerator]
  erw [Choreo.eval_bind, Choreo.eval_bind, h₁, h₂]
  dsimp only [Choreo.withInputOracles]
  erw [Choreo.eval.eq_3, Choreo.eval.eq_3, Choreo.eval_bind, Choreo.eval_bind, h₃, h₄]
  dsimp only [Choreo.withInputOracles]
  simp only [Choreo.eval, term]
  exact ⟨_, _, rfl, rfl⟩

/-- Freeze each gather at the attached data for the soundness proof of this particular input. -/
private def freeze {ms : List MemberShape} (members : HostedMembers O ms) (data : O.Data) :
    HostedMembers B ms := fun i =>
  ⟨fun _ => (members i).summand data, fun _ => (members i).degreeOf_summand_le data,
    fun _ => (members i).outputs data, (members i).expectedFinalClaim⟩

/-- A nonempty gather list selects the prefixed case of the configured verifier. -/
private lemma prefixed_sound {domain : TraceDomain} (r : NativeRouting domain B)
    {ms : List MemberShape} (h : ms ≠ []) (g : Gathers B ms)
    (hs : r.SumsToClaim) (hf : r.FinalValueMatches) (hg : GatherShape ms) :
    letI : Choreo.HasUniformChallenges (prefixedProtocolSpecParts ms) :=
      @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
        @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance
    (Choreo.oracleVerifier (prefixedProtocol domain r g)).rbrSoundnessUsing
      (gatheredInputLanguage r g) (gatheredOutputLanguage r g)
      ⟨Choreo.uniformDraw (prefixedProtocolSpecParts ms)⟩ (prefixedRoundError ms) := by
  cases ms with
  | nil => contradiction
  | cons m ms => exact configured_round_by_round_sound domain B r (m :: ms) g hs hf hg

variable (v : BridgeView O) (r : NativeRouting ⟨v.logT⟩ (bitsOracle v.admitted))
  (cov : CoverageOutput v.logRecords v.sourceCount v.registration.endpointCount)
  (x : Input ⟨v.logT⟩) (data : O.Data)

/-- The configured gathers use the same source order as registration. -/
private def gathered : GatheredInput ⟨v.logT⟩ (gatherShapes v.sourceCount).length :=
  ⟨x, cov.gatherValues ∘ Fin.cast (by simp [gatherShapes])⟩

/-- The native values and pending claims project to the configured router's output. -/
private lemma output_ok (hOut : RegisteredSlotsOutputIff) (u : Fin 2 → F128)
    (y : PrefixOutput slotsShape (gatherShapes v.sourceCount)) :
    let reg := (⟨![slotClaim x u], cov⟩ : RegisteredSlots v slotsShape)
    let ms := gatherMembers v reg.weights
    y.2.2.1 = nativeValues r x (v.trace data) y.1 →
    (pendingOfPrefix slotsShape v.sourceCount y, data) ∈ pendingLanguage v reg.weights →
    (gatheredOutput (shapes := gatherShapes v.sourceCount) (gathered v cov x) u y, v.trace data) ∈
      gatheredOutputLanguage r (freeze ms data) := by
  intro reg ms hv hp
  constructor
  · intro router
    change y.2.2.1 (routerIndex router) = _
    erw [hv, nativeValues_def]
    cases router <;> rfl
  · let native := slotsNativeOnTrace v r x u
    let exit := cubeSum (prefixTailPolynomial native (gatherShapes v.sourceCount) wordBits
      y.2.1 (prefixHead wordBits y.1) data)
    let z : PrefixOutput slotsShape (gatherShapes v.sourceCount) :=
      (y.1, y.2.1, y.2.2.1, exit, y.2.2.2.2)
    have hr := ((hOut native v reg z data (by decide)).mpr ⟨hv, rfl, hp⟩).1.2
    have point : (fun i : Fin wordBits => y.1 (bitSlot i)) = prefixHead wordBits y.1 := by
      funext i
      rw [prefixHead, dite_eq_left (show i.val < slotsShape.rounds from
        lt_of_lt_of_le i.isLt (by decide))]
      rfl
    refine hr.trans (Finset.sum_congr rfl fun j _ => ?_)
    dsimp only [z]
    rw [← point]
    rfl

include r in
/-- The frozen gathers test the same registered values on the trace. -/
private lemma input_ok (hIn : RegisteredSlotsInputIff)
    (hg : ∀ j, (gathered v cov x).gatherValues j =
      cubeSum ((gatherMembers v (gatherWeight v.registration v.live cov.membershipPoint
        cov.coefficients) j).summand data)) : (cov, data) ∈ coverageOutputLanguage v := by
  let native := slotsNativeOnTrace v r x 0
  let reg : RegisteredSlots v slotsShape := ⟨fun i => cubeSum (native.summand i data), cov⟩
  have h := (hIn native v reg data).2.2
  apply And.left ∘ h.mp
  simp only [hostInputLanguage, Set.mem_ofPred_eq, RegisteredSlots.projectInput, slotsPrefixInput,
    Fin.append_left, Fin.append_right]
  exact ⟨fun _ => rfl, hg⟩

-- The dependent transcript splits unfold both prefixed scripts and their oracle maps.
set_option maxHeartbeats 400000 in
/-- Simulate the registered transcript on the native trace, retaining both committed tables. -/
private lemma simulate (hOut : RegisteredSlotsOutputIff)
    (tr : OracleTranscript (prefixedProtocolSpec (gatherShapes v.sourceCount))) :
    let w := gatherWeight v.registration v.live cov.membershipPoint cov.coefficients
    let g : Gathers (bitsOracle v.admitted) (gatherShapes v.sourceCount) :=
      freeze (gatherMembers v w) data
    (Choreo.oracleVerifier (registeredSlots v r cov)).validAcceptance (x, data) tr
      {z | z.1.result.2.2.1 = nativeValues r z.1.input (v.trace z.2) z.1.result.1 ∧
        (z.1.pending, z.2) ∈ pendingLanguage v w} →
    (Choreo.oracleVerifier (prefixedProtocol ⟨v.logT⟩ r g)).validAcceptance
      (gathered v cov x, v.trace data) tr (gatheredOutputLanguage r g) := by
  intro w g h
  rw [Choreo.oracleVerifier_validAcceptance_iff] at h ⊢
  rcases tr with ⟨u, rest⟩
  rw [← Generic.Transcript.append_split (prefixProtocolSpec slotsShape
    (gatherShapes v.sourceCount) wordBits) (fun _ => OracleProtocolSpec.done) rest] at h ⊢
  generalize Generic.Transcript.split _ _ rest = pieces at h ⊢
  rcases pieces with ⟨body, ⟨⟩⟩
  obtain ⟨cs, y, ha, hb⟩ := prefix_eval (slotsNativeOnTrace v r x u)
    (slotsNative r x u) (gatherMembers v w) g rfl wordBits
    (prefixClaims (gathered v cov x) u) data (v.trace data) body
  dsimp only [registeredSlots, prefixedProtocol] at h ⊢
  erw [Choreo.eval.eq_6, Choreo.eval_bind] at h ⊢
  dsimp only [slotsPrefixProtocol, prefixRun] at h ⊢
  simp only [ReplayProofs.prefix_claims v x cov u] at h
  dsimp only [RegisteredSlots.weights, gathered, w] at h ha hb ⊢
  simp only [ha] at h
  simp only [hb]
  exact ⟨h.1, output_ok v r cov x data hOut u y h.2.1 h.2.2⟩

/-- Transfer the configured router's soundness tree one attached oracle at a time. -/
theorem registered_slots_round_by_round_sound (hIn : RegisteredSlotsInputIff)
    (hOut : RegisteredSlotsOutputIff) : RegisteredSlotsRoundByRoundSound := by
  intro O v r cov hs hf
  have ne : gatherShapes v.sourceCount ≠ [] := by
    intro h
    have hlen := congrArg List.length h
    simp [gatherShapes] at hlen
    have := v.registration.adviceSource.isLt
    omega
  have shape : GatherShape (gatherShapes v.sourceCount) := by
    intro m hm
    rw [(List.mem_replicate.mp hm).2]
    exact ⟨rfl, fun _ => rfl⟩
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨x, data⟩ hx => ?_
  let w := gatherWeight v.registration v.live cov.membershipPoint cov.coefficients
  let g : Gathers (bitsOracle v.admitted) (gatherShapes v.sourceCount) :=
    freeze (gatherMembers v w) data
  have bad : (gathered v cov x, v.trace data) ∉ gatheredInputLanguage r g :=
    fun h => hx ⟨h.1, input_ok v r cov x data hIn h.2⟩
  exact (HostProofs.soundnessTree (prefixed_sound r ne g hs hf shape) bad).weaken
    (fun h => h) (simulate v r cov x data hOut)

end BinaryJoltQed.Piop.Integer.Bridge.SlotProofs
