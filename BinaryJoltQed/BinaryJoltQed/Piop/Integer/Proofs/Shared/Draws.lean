import BinaryJoltQed.Piop.Integer.SharedCycleStatements

/-!
# Residual tests along the challenge path of a host batch

The host challenges fix the residual polynomial one coordinate at a time. The existing degree
bounds cover the resulting tests.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.SharedDraws

open Interactive Interaction OracleComp Hosted Bridge Verifier.Transcript Sumcheck PFunctor FreeM
open scoped ENNReal NNReal

variable {bundle : OracleBundle} {view : BridgeView bundle} {shape : NativeShape}
  {shapes : List MemberShape}

/-- Strengthen completeness using the input and the verifier's decision on each transcript. -/
theorem strengthen {p : OracleProtocolSpec} {X Y : Type}
    (r : OracleReduction p X bundle Unit Y bundle Unit)
    (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles p))
    {a a' : Set (X × bundle.Data)} {b b' : Set (Y × bundle.Data)}
    (complete : r.completeness oracle {x | x.1 ∈ a} {y | y.1 ∈ b} 0)
    (input : a' ⊆ a)
    (output : ∀ x ∈ a', ∀ tr y, r.verifier.decisionOn x tr = some y → y ∈ b → y ∈ b') :
    r.completeness oracle {x | x.1 ∈ a'} {y | y.1 ∈ b'} 0 := by
  let : MeasurableSpace (Outcome oracleRoles p (fun _ => (Y × bundle.Data) × Unit)
    (Y × bundle.Data)) := ⊤
  intro x w hx
  refine (complete x w (input hx)).trans ?_
  change 𝒟[oracle.experiment (r.runOutcome x.1 x.2 w)] _ ≤
    𝒟[oracle.experiment (r.runOutcome x.1 x.2 w)] _
  rw [← prEvent_eq_evalDist_of_discrete, ← prEvent_eq_evalDist_of_discrete]
  refine prEvent_mono_of_support _ _ _ fun obs supported good => ?_
  obtain ⟨y, accepted, reported, hy⟩ := OutputJudgement.ofPair_honest_iff.mp good
  refine OutputJudgement.ofPair_honest_iff.mpr ⟨y, accepted, reported, output x hx obs.1 y ?_ hy⟩
  have run := StatefulOracle.support_experiment_subset _ _ supported
  rw [OracleReduction.runOutcome, OracleVerifier.run_eq] at run
  simp only [mem_support_bind_iff, mem_support_pure_iff] at run
  obtain ⟨⟨tr, out, _⟩, _, rfl⟩ := run
  exact accepted

/-- Choosing the failed input test before the draws preserves the common error budget. -/
theorem joint {p : OracleProtocolSpec} {X Y : Type} (v : OracleVerifier p X Y bundle bundle)
    {a b c : Set (X × bundle.Data)} {u w z : Set (Y × bundle.Data)}
    {draw : QueryImpl (challengeSpec oracleRoles p) ProbComp}
    {err : ChallengeNode oracleRoles p → ℝ≥0∞}
    (first : v.rbrSoundnessUsing a u draw err) (second : v.rbrSoundnessUsing b w draw err)
    (input : ∀ x, x ∈ a → x ∈ b → x ∈ c)
    (left : z ⊆ u) (right : z ⊆ w) : v.rbrSoundnessUsing c z draw err := by
  classical
  rw [OracleVerifier.rbrSoundnessUsing_iff] at first second ⊢
  obtain ⟨f, hf⟩ := first
  obtain ⟨g, hg⟩ := second
  refine ⟨{ toFun := fun path hist x =>
              if x ∈ a then g.toFun path hist x else f.toFun path hist x
            emptyTranscript := ?_
            proverMove := ?_
            fullTranscript := ?_ }, ?_⟩
  · intro x h
    split at h
    · exact input x ‹_› (g.emptyTranscript x h)
    · exact (‹x ∉ a› (f.emptyTranscript x h)).elim
  · intro move next path hist x owner
    by_cases ha : x ∈ a
    · simp only [ha, ↓reduceIte]; exact g.proverMove path hist x owner
    · simp only [ha, ↓reduceIte]; exact f.proverMove path hist x owner
  · rintro path hist x h ⟨y, decision, hy⟩
    split at h
    · exact g.fullTranscript path hist x h ⟨y, decision, right hy⟩
    · exact f.fullTranscript path hist x h ⟨y, decision, left hy⟩
  · intro x hx move next path owner hist
    by_cases ha : x ∈ a
    · simp only [ha, ↓reduceIte]
      exact hg x (fun hb => hx (input x ha hb)) move next path owner hist
    · simp only [ha, ↓reduceIte]
      exact hf x ha move next path owner hist

/-- The portion of a host transcript after the independent batching vector. -/
abbrev suffixSpec (shape : NativeShape) (shapes : List MemberShape) (n : ℕ) :=
  FreeM.append (scheduledSumcheckProtocolSpec (hostDegreeBound shape shapes)
    (degreeLeftOf (degreeSchedule shape shapes)) n) fun _ => hostTerminalProtocolSpec shape shapes

/-- Read the challenges in chronological order, skipping the intervening messages. -/
def challenges (shape : NativeShape) (shapes : List MemberShape) :
    (n : ℕ) → OracleTranscript (suffixSpec shape shapes n) → List F128
  | 0, _ => []
  | n + 1, ⟨_, z, tr⟩ => z :: challenges shape shapes n tr

/-- Scheduled rounds preserve the oracles and append precisely the challenges on the wire. -/
theorem roundsEval (n : ℕ) (data : bundle.Data)
    (x : F128 × (hostSummand bundle shape shapes).Stmt n)
    (tr : OracleTranscript (scheduledSumcheckProtocolSpec (hostDegreeBound shape shapes)
      (degreeLeftOf (degreeSchedule shape shapes)) n))
    (tail : OracleTranscript (hostTerminalProtocolSpec shape shapes)) :
    let result := (scheduledSumcheck (hostSummand bundle shape shapes)
      (degreeLeftOf (degreeSchedule shape shapes)) n Unit x).eval data tr
    result.2.2 = data ∧ result.2.1.2.2 = x.2.2 ++ challenges shape shapes n
      (Generic.Transcript.append _ (fun _ => hostTerminalProtocolSpec shape shapes) tr tail) := by
  induction n with
  | zero => exact ⟨rfl, (List.append_nil _).symm⟩
  | succ n ih =>
    obtain ⟨msg, z, rest⟩ := tr
    let s := hostSummand bundle shape shapes
    let degree := degreeLeftOf (degreeSchedule shape shapes)
    let codec := scheduledCodec (hostDegreeBound shape shapes) (degree n)
    let step := s.roundWith ![0, 1] codec n Unit x
    let one : OracleTranscript codec.roundProtocolSpec := ⟨msg, z, ⟨⟩⟩
    have eq := Choreo.eval_bind step (scheduledSumcheck s degree n Unit) data one rest
    let y := (step.eval data one).2.1
    have prev : y.2.2 = x.2.2 ++ ([z] : List F128) := rfl
    have restEval := ih y rest
    dsimp only at restEval ⊢
    have dataEq := congrArg (fun r => r.2.2) eq
    have listEq := congrArg (fun r => r.2.1.2.2) eq
    refine ⟨dataEq.trans restEval.1, listEq.trans (restEval.2.trans ?_)⟩
    rw [prev, List.append_assoc]
    rfl

/-- Evaluation after the batching challenge starts the continuation at the weighted claim. -/
private theorem batchEval {n : ℕ} {Y : Type} {p : OracleProtocolSpec}
    (claims : Fin n → F128) (weights : Fin n → F128) (data : bundle.Data)
    (s : F128 × (Fin n → F128) × (Fin n → Unit) →
      Choreo .oracle (.base bundle) bundle Unit Unit Y p) (tr : OracleTranscript p) :
    ((Batching.combineClaims (Stmt := fun _ => Unit) (B := bundle)
      (CoreDefinitions.independentGenerator (Fin n) F128) Unit
      (fun i => (claims i, ()))).bind s).eval data ⟨weights, tr⟩ =
      (s (weights ⬝ᵥ claims, weights, fun _ => ())).eval data tr :=
  Choreo.eval_bind (Batching.combineClaims (Stmt := fun _ => Unit) (B := bundle)
    (CoreDefinitions.independentGenerator (Fin n) F128) Unit (fun i => (claims i, ())))
    s data ⟨weights, ⟨⟩⟩ tr

/-- The host output keeps the original oracle data and reports the actual draw vector. -/
theorem hostEval (native : NativePart bundle shape) (members : HostedMembers bundle shapes)
    (claims : Fin (shape.claimCount + shapes.length) → F128) (data : bundle.Data)
    (weights : Fin (shape.claimCount + shapes.length) → F128)
    (tr : OracleTranscript (suffixSpec shape shapes (hostRounds shape shapes))) :
    let result := (hostProtocol native members claims).eval data ⟨weights, tr⟩
    result.2.2 = data ∧ result.2.1.1 = pointOfChallenges (hostRounds shape shapes)
      (challenges shape shapes (hostRounds shape shapes) tr) := by
  let p := hostRoundsProtocolSpec shape shapes
  let q := fun _ : Path p => hostTerminalProtocolSpec shape shapes
  obtain ⟨rounds, tail, rfl⟩ : ∃ (rounds : OracleTranscript p)
      (tail : OracleTranscript (hostTerminalProtocolSpec shape shapes)),
      tr = Generic.Transcript.append p q rounds tail :=
    ⟨_, _, (Generic.Transcript.append_split p q tr).symm⟩
  have h := roundsEval (shape := shape) (shapes := shapes) (hostRounds shape shapes) data
    (weights ⬝ᵥ claims, hostInitialStatement native members weights) rounds tail
  dsimp only [hostProtocol]
  rw [batchEval]
  dsimp only [p, q]
  erw [Choreo.eval_bind]
  obtain ⟨values, outputs, _⟩ := tail
  exact ⟨h.1, congrArg (pointOfChallenges (hostRounds shape shapes)) h.2⟩

/-- The degree charge for the remaining scheduled rounds, before the two final messages. -/
def suffixError (shape : NativeShape) (shapes : List MemberShape) (n : ℕ) :
    ChallengeNode oracleRoles (suffixSpec shape shapes n) → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (scheduledSumcheckProtocolSpec (hostDegreeBound shape shapes)
      (degreeLeftOf (degreeSchedule shape shapes)) n)
    (fun _ => hostTerminalProtocolSpec shape shapes)
    (scheduledRbrError (hostDegreeBound shape shapes)
      (degreeLeftOf (degreeSchedule shape shapes)) n) fun _ _ => 0

/-- A transcript contributes exactly one challenge per scheduled round. -/
theorem challenges_length (n : ℕ) (tr : OracleTranscript (suffixSpec shape shapes n)) :
    (challenges shape shapes n tr).length = n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    obtain ⟨msg, z, tr⟩ := tr
    rw [challenges, List.length_cons, ih]

/-- The residual state after a chronological list of challenges. -/
def passes (columns : PointerColumns view) (data : bundle.Data) (xs : List F128) : Prop :=
  columns.ResidualsVanish data (pointOfChallenges xs.length xs)

/-- Appending the next draw in the script extends the prefix by one coordinate. -/
theorem snocPoint (xs : List F128) (z : F128) :
    pointOfChallenges (xs.length + 1) (xs ++ [z]) =
      Fin.snoc (α := fun _ : Fin (xs.length + 1) => F128) (pointOfChallenges xs.length xs) z := by
  funext i
  cases i using Fin.lastCases with
  | last =>
    rw [Fin.snoc_last]
    simp [pointOfChallenges, List.getD_eq_getElem?_getD]
  | cast j =>
    rw [Fin.snoc_castSucc]
    simp [pointOfChallenges, List.getD_eq_getElem?_getD]

/-- A false state can be repaired by at most two uniform field draws. -/
theorem nextBound (roots : CycleResidualRootsLe) (columns : PointerColumns view)
    (data : bundle.Data) (xs : List F128) (lt : xs.length < view.logT)
    (fail : ¬ passes columns data xs) (d : ℕ) (hd : 2 ≤ d) :
    Pr{let z ← $ᵗ F128}[passes columns data (xs ++ [z])] ≤
      (((d : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞) := by
  classical
  obtain ⟨s, card, contains⟩ := roots columns data _ lt (pointOfChallenges xs.length xs) fail
  rw [ENNReal.coe_div (by simp), ENNReal.coe_natCast, ENNReal.coe_natCast,
    SampleableType.prEvent_uniformSample_le_div_iff]
  refine (Finset.card_le_card ?_).trans (card.trans hd)
  intro z hz
  have pass := (Finset.mem_filter.mp hz).2
  apply contains
  unfold passes at pass
  rw [List.length_append, List.length_singleton, snocPoint] at pass
  exact pass

/-- Each challenge binds the next coordinate under the ordinary host degree charge. -/
def residualTree (roots : CycleResidualRootsLe) (columns : PointerColumns view)
    (data : bundle.Data) (shape : NativeShape) (shapes : List MemberShape)
    (rounds : hostRounds shape shapes = view.logT)
    (degrees : ∀ i, 2 ≤ degreeSchedule shape shapes i)
    (n : ℕ) (xs : List F128) (size : xs.length + n = view.logT) :
    RBRSoundnessTree oracleRoles (suffixSpec shape shapes n) (passes columns data xs)
      (fun tr => passes columns data (xs ++ challenges shape shapes n tr))
      ⟨Choreo.uniformDraw (suffixSpec shape shapes n)⟩ (suffixError shape shapes n) := by
  induction n generalizing xs with
  | zero =>
    refine .messageKeep fun _ => .messageKeep fun _ => .done fun bad h => bad ?_
    simpa only [challenges, List.append_nil] using h
  | succ n ih =>
    refine .messageKeep fun _ => .oracleChallenge (rest := suffixSpec shape shapes n)
      (fun z : F128 => passes columns data (xs ++ [z]))
      (fun bad => ?_) fun z => ?_
    · have hn : n < hostRounds shape shapes := by omega
      have degree : 2 ≤ degreeLeftOf (degreeSchedule shape shapes) n := by
        rw [degreeLeftOf, dite_eq_left hn]
        exact degrees _
      exact nextBound roots columns data xs (by omega) bad _ degree
    · refine (ih (xs ++ [z]) (by simp; omega)).weaken (fun h => h) ?_
      intro tr pass
      simpa only [List.append_assoc, List.singleton_append, challenges] using pass

/-- When lengths agree, the host tail uses the entire challenge list. -/
theorem fullTail {n m : ℕ} (h : m = n) (xs : List F128) :
    tailPoint n (pointOfChallenges m xs) = pointOfChallenges n xs := by
  subst m
  funext i
  simp [tailPoint, pointOfChallenges, i.isLt]

/-- The side condition on all host outputs is sound under the existing vector of errors. -/
theorem residualSound (roots : CycleResidualRootsLe)
    (columns : PointerColumns view) (native : NativePart bundle shape)
    (members : HostedMembers bundle shapes)
    (rounds : hostRounds shape shapes = view.logT)
    (degrees : ∀ i, 2 ≤ degreeSchedule shape shapes i) :
    (Choreo.oracleVerifier (hostProtocol native members)).rbrSoundnessUsing
      {x | passes columns x.2 []}
      {y | columns.ResidualsVanish y.2 (tailPoint view.logT y.1.1)}
      ⟨Choreo.uniformDraw (hostProtocolSpec shape shapes)⟩ (hostRbrError shape shapes) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨claims, data⟩ bad => ?_
  refine .oracleChallenge (fun _ => False) (fun _ => ?_) fun weights => ?_
  · exact (prEvent_eq_zero_of_forall_not _ _ fun _ h => h).trans_le bot_le
  refine (residualTree roots columns data shape shapes rounds degrees (hostRounds shape shapes)
    [] (by simpa using rounds)).weaken (fun _ => bad) ?_
  intro tr accepted
  rw [Choreo.oracleVerifier_validAcceptance_iff] at accepted
  have result := accepted.2
  obtain ⟨dataEq, pointEq⟩ := hostEval native members claims data weights tr
  simp only [Set.mem_ofPred_eq, dataEq, pointEq, fullTail rounds] at result
  simp only [passes, List.nil_append]
  rw [(challenges_length (shape := shape) (shapes := shapes) _ tr).trans rounds]
  exact result

end BinaryJoltQed.Piop.Integer.SharedDraws
