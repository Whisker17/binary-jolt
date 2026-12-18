import BinaryJoltQed.Piop.Hosted.Statements
import ArkLib.Interactive.Choreo.BindLaws

/-!
# Decoding a host with no members

Decoding preserves the verifier's full evaluation on arbitrary rounds. On true inputs it
also preserves the support of the honest run in the forward direction. Both facts hold before
the terminal check, where the two protocols report different numbers of values.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Hosted

open CPoly Interactive Interaction OracleComp Sumcheck Verifier.Transcript CoreDefinitions
open Sumcheck.Impl.Representation (Message evaluate)
open scoped Interactive.Choreo.ProtocolNotation

variable {bound : ℕ} (S : Summand F128 bound) (degreeLeft : ℕ → ℕ)

local notation "grid₂" => (![0, 1] : Fin 2 → F128)

/-- Lifting a message to its own bound keeps its coefficients. -/
private theorem liftSame (g : Message F128 bound) : liftMessage bound g = g :=
  Message.ofFn_coeff g

/-- Decoding the scheduled transcript preserves every check and the full loop output. -/
private theorem evalScheduled (n : ℕ) (c : F128 × S.Stmt n) (o : (S.Oracle n).Data)
    (tr : OracleTranscript (scheduledSumcheckProtocolSpec bound degreeLeft n)) :
    (scheduledSumcheck S degreeLeft n Unit c).eval o tr =
      (S.sumcheck grid₂ n Unit c).eval o
        (decodeScheduledTranscript bound bound degreeLeft n c.1 tr) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    obtain ⟨msg, r, tr⟩ := tr
    obtain ⟨t, x⟩ := c
    let codec := scheduledCodec bound (degreeLeft n)
    let g := codec.decode (Rule.grid grid₂) t msg
    have h₁ := Choreo.eval_bind (S.roundWith grid₂ codec n Unit (t, x))
      (scheduledSumcheck S degreeLeft n Unit) o
      (⟨msg, r, ⟨⟩⟩ : OracleTranscript codec.roundProtocolSpec) tr
    have h₂ := Choreo.eval_bind (S.round grid₂ n Unit (t, x)) (S.sumcheck grid₂ n Unit) o
      (⟨g, r, ⟨⟩⟩ : OracleTranscript (roundProtocolSpec F128 bound))
      (decodeScheduledTranscript bound bound degreeLeft n (evaluate F128 bound g r) tr)
    rw [decodeScheduledTranscript, liftSame]
    refine h₁.trans (Eq.trans ?_ h₂.symm)
    rw [Summand.eval_roundWith, Summand.eval_round]
    exact congrArg (fun e => ([_] ++ e.1, e.2.1, e.2.2))
      (ih (evaluate F128 bound g r, S.fixStmt r x) ((S.fixOracle r).f o) tr)

/-- With accurate decoding and a true target, every challenge gives exactly one round outcome. -/
private theorem honestRound (C : Codec F128 bound) (n : ℕ) (t : F128) (x : S.Stmt (n + 1))
    (o : (S.Oracle (n + 1)).Data) (g : Message F128 bound)
    (hg : g = roundMessage bound grid₂ (S.poly x o))
    (hsum : ∑ i, evaluate F128 bound g (grid₂ i) = t)
    (hdec : C.decode (Rule.grid grid₂) t (C.encode g) = g) :
    ∀ obs, obs ∈ support (Choreo.jointRun (S.roundWith grid₂ C n) (t, x) o ()) ↔
      ∃ r : F128, obs = ⟨⟨C.encode g, r, ⟨⟩⟩,
        (((evaluate F128 bound g r, S.fixStmt r x), (S.fixOracle r).f o), ()),
        some ((evaluate F128 bound g r, S.fixStmt r x), (S.fixOracle r).f o)⟩ := by
  subst g
  intro obs
  simp only [Choreo.jointRun, Summand.roundWith, Choreo.withInputOracles,
    Choreo.jointRunAux_send, Choreo.liftUnif_pure, pure_bind, Choreo.jointRunAux_check,
    Choreo.jointRunAux_challenge, Choreo.jointRunAux_finish, simulateQ_bind, simulateQ_pure,
    support_bind, support_pure, Set.mem_iUnion, Set.mem_singleton_iff, exists_prop,
    Choreo.VerifierComp.eval_monadPure, OracleMap.weaken, Choreo.PrefixOf.map, OracleMap.comp,
    OracleMap.id, Function.comp_apply, hdec, hsum, decide_true, List.all_nil, Bool.and_true,
    ite_true, Choreo.support_simulateQ_liftChalMessage, Choreo.support_drawRootChal,
    Set.mem_univ, true_and]
  constructor
  · rintro ⟨_, ⟨r, rfl⟩, rfl⟩
    exact ⟨r, rfl⟩
  · rintro ⟨r, rfl⟩
    exact ⟨_, ⟨r, rfl⟩, rfl⟩

variable {O : OracleBundle} {shape : NativeShape}

/-- With no members the native window starts at the first host round. -/
private theorem emptyDegrees (shape : NativeShape) (i : Fin shape.rounds) :
    degreeSchedule shape [] i = shape.degrees i := by
  change paddedDegree shape.rounds shape.rounds shape.degrees i = _
  simp [paddedDegree, i.isLt]

/-- With no members the maximum degree is the native maximum degree. -/
private theorem emptyBound (shape : NativeShape) :
    hostDegreeBound shape [] = nativeMaxDegree shape :=
  congrArg (fun d : Fin shape.rounds → ℕ => Finset.univ.sup d) (funext (emptyDegrees shape))

/-- With no members the host summand contains exactly the weighted native summands. -/
private theorem emptyPolynomial (native : NativePart O shape) (members : HostedMembers O [])
    (weights : Fin shape.claimCount → F128) (data : O.Data) :
    hostPolynomial native members weights data = nativePolynomial native weights data := by
  have hEmbed (p : MvPolynomial (Fin shape.rounds) F128) :
      tailEmbed shape.rounds shape.rounds p = p := by
    simp [tailEmbed]
    exact DFunLike.congr_fun MvPolynomial.rename_id p
  have hidle : idleSelector shape.rounds (shape.rounds - shape.rounds) = 1 := by
    apply Finset.prod_eq_one
    simp
  unfold hostPolynomial
  refine (congrArg₂ (· + ·) ?_ (Finset.sum_eq_zero (fun i _ => i.elim0))).trans (add_zero _)
  refine Finset.sum_congr rfl fun i _ => ?_
  change MvPolynomial.C (σ := Fin shape.rounds) (weights i) *
    idleSelector shape.rounds (shape.rounds - shape.rounds) *
    tailEmbed shape.rounds shape.rounds (native.summand i data) =
      MvPolynomial.C (σ := Fin shape.rounds) (weights i) * native.summand i data
  rw [hidle, hEmbed, mul_one]

/-- The full window reads the whole point. -/
private theorem tailFull {n : ℕ} (point : Fin n → F128) : tailPoint n point = point := by
  funext i
  simp [tailPoint, i.isLt]

attribute [local instance] fieldComparison lawfulFieldComparison

/-- An honest scheduled run decodes to a plain run with identical public and private outputs. -/
private theorem honestScheduled (hcodec : ScheduledCodecRecovers) (n : ℕ)
    (hschedule : ∀ k < n, 1 ≤ degreeLeft k ∧ degreeLeft k ≤ bound)
    (t : F128) (x : S.Stmt n) (o : (S.Oracle n).Data)
    (htrue : ((t, x), o) ∈ S.language grid₂ n)
    (hdegree : ∀ i : Fin n, (S.poly x o).val.degreeOf i ≤ degreeLeft (n - 1 - i.val)) :
    ∀ obs ∈ support (Choreo.jointRun (scheduledSumcheck S degreeLeft n) (t, x) o ()),
      ⟨decodeScheduledTranscript bound bound degreeLeft n t obs.1, obs.2⟩ ∈
        support (Choreo.jointRun (S.sumcheck grid₂ n) (t, x) o ()) := by
  induction n generalizing t with
  | zero => exact fun obs hobs => hobs
  | succ n ih =>
    let codec := scheduledCodec bound (degreeLeft n)
    let g := roundMessage bound grid₂ (S.poly x o)
    have hsum : ∑ i, evaluate F128 bound g (grid₂ i) = t :=
      (sum_evaluate_roundMessage bound grid₂ (S.poly x o)).trans htrue
    have hg : g.val.degree ≤ (degreeLeft n : WithBot ℕ) :=
      roundPolynomial_degree_le _ grid₂ _ (by simpa using hdegree 0)
    obtain ⟨hpos, hle⟩ := hschedule n (by omega)
    have hdec : codec.decode (Rule.grid grid₂) t (codec.encode g) = g := by
      have h := hcodec.1 bound _ hpos hle g hg
      rwa [Rule.apply_grid, hsum] at h
    intro obs hobs
    obtain ⟨o₁, h₁, o₂, h₂, rfl⟩ := (Choreo.mem_support_jointRunAux_bindPath_iff
      (S.roundWith grid₂ codec n Unit (t, x))
      (fun _ => scheduledSumcheck S degreeLeft n Unit) () o true obs).mp hobs
    obtain ⟨r, rfl⟩ := (honestRound S codec n t x o g rfl hsum hdec _).mp h₁
    have hnext : ((evaluate F128 bound g r, S.fixStmt r x), (S.fixOracle r).f o) ∈
        S.language grid₂ n := by
      simp [Summand.language, sumcheckLang, Summand.poly_fixStmt_fixOracle, g,
        evaluate_roundMessage_eq_sum_fixFirstVar]
    have hremaining (j : Fin n) :
        (S.poly (S.fixStmt r x) ((S.fixOracle r).f o)).val.degreeOf j ≤
          degreeLeft (n - 1 - j.val) := by
      rw [Summand.poly_fixStmt_fixOracle]
      have hj := hdegree j.succ
      rw [show n + 1 - 1 - j.succ.val = n - 1 - j.val by simp only [Fin.val_succ]; omega] at hj
      exact (CMvPolynomial.degreeOf_partialEvalFirst_le r j (S.poly x o).val).trans hj
    have htail := ih (fun k hk => hschedule k (by omega)) _ _ _ hnext hremaining o₂ h₂
    have hround := (honestRound S .plain n t x o g rfl hsum rfl
      ⟨⟨g, r, ⟨⟩⟩, (((evaluate F128 bound g r, S.fixStmt r x), (S.fixOracle r).f o), ()),
        some ((evaluate F128 bound g r, S.fixStmt r x), (S.fixOracle r).f o)⟩).mpr ⟨r, rfl⟩
    apply (Choreo.mem_support_jointRunAux_bindPath_iff
      (S.round grid₂ n Unit (t, x)) (fun _ => S.sumcheck grid₂ n Unit) () o true _).mpr
    refine ⟨_, hround, _, htail, ?_⟩
    change (⟨decodeScheduledTranscript bound bound degreeLeft (n+1) t
      ⟨codec.encode g, r, o₂.1⟩, o₂.2⟩ :
      Outcome oracleRoles (sumcheckProtocolSpec F128 bound (n+1))
        (fun _ => ((F128 × S.Stmt 0) × (S.Oracle 0).Data) × Unit)
        ((F128 × S.Stmt 0) × (S.Oracle 0).Data)) = _
    rw [decodeScheduledTranscript, liftSame]
    dsimp only [codec] at hdec ⊢
    rw [hdec]
    rfl

/-- The protocol of an empty host with its degree bound made explicit. -/
private def emptyBatch (native : NativePart O shape) (members : HostedMembers O [])
    (b : ℕ) :
    Choreo.OracleScript (Fin shape.claimCount → F128) O (HostOutput shape []) O
      (hostProtocolSpec shape []) :=
  protocol
    input claims
    run (target, weights, _) ← fun _ =>
      Batching.combineClaims (Stmt := fun _ => Unit) (B := O)
        (independentGenerator (Fin shape.claimCount) F128) Unit (fun i => (claims i, ()))
    run (finalClaim, (_, challenges)), oracles data ← fun _ =>
      scheduledSumcheck (symbolicSummand O b).recordChallenges
        (degreeLeftOf (degreeSchedule shape [])) shape.rounds Unit
        (target, (fun data => boundedInput b (nativePolynomial native weights data), []))
    prover sends values : Fin shape.valueCount → F128 :=
      native.values data (tailPoint shape.rounds (pointOfChallenges shape.rounds challenges))
    prover sends reports :
        (m : Fin ([] : List MemberShape).length) →
          Fin (([] : List MemberShape).get m).outputCount → F128 :=
      honestMemberOutputs shape members data (pointOfChallenges shape.rounds challenges)
    verifier checks "at most one deferral" : deferralCount [] ≤ 1
    verifier checks "hosted terminal" : (deferredMember []).isSome ∨
      finalClaim = expectedFinalValue native members weights
        (pointOfChallenges shape.rounds challenges) values reports
    output (pointOfChallenges shape.rounds challenges, weights, values, reports,
      (deferredMember []).map fun _ => finalClaim - expectedFinalValue native members weights
        (pointOfChallenges shape.rounds challenges) values reports), oracles data

/-- Use the native degree bound throughout the empty host. -/
private theorem emptyBatchEq (native : NativePart O shape) (members : HostedMembers O []) :
    hostProtocol native members = emptyBatch native members (nativeMaxDegree shape) := by
  rw [← emptyBound]
  funext claims
  simp only [hostProtocol, hostInitialStatement, emptyPolynomial]
  rfl

/-- The compressed wire type is independent of the ambient degree bound. -/
private theorem emptyDecode (shape : NativeShape) (t : F128)
    (body : OracleTranscript (hostRoundsProtocolSpec shape [])) :
    decodeScheduledTranscript (hostDegreeBound shape []) (nativeMaxDegree shape)
        (degreeLeftOf (degreeSchedule shape [])) shape.rounds t body =
      decodeScheduledTranscript (nativeMaxDegree shape) (nativeMaxDegree shape)
        (degreeLeftOf (degreeSchedule shape [])) shape.rounds t body :=
  congrArg (fun b => decodeScheduledTranscript b (nativeMaxDegree shape)
    (degreeLeftOf (degreeSchedule shape [])) shape.rounds t body) (emptyBound shape)

/-- The expected value of an empty host reduces to its native terms. -/
private theorem emptyExpected (native : NativePart O shape) (members : HostedMembers O [])
    (weights : Fin shape.claimCount → F128) (point : Fin shape.rounds → F128)
    (values : Fin shape.valueCount → F128) (reports) :
    expectedFinalValue native members weights point values reports =
      ∑ i, weights i * native.term point values i := by
  have hidle : idleScale (shape.rounds - shape.rounds) point = 1 := by
    apply Finset.prod_eq_one
    simp
  unfold expectedFinalValue
  refine (congrArg₂ (· + ·) ?_ (Finset.sum_eq_zero (fun i _ => i.elim0))).trans (add_zero _)
  refine Finset.sum_congr rfl fun i _ => ?_
  change weights i * idleScale (shape.rounds - shape.rounds) point *
    native.term (tailPoint shape.rounds point) values i = _
  rw [hidle, mul_one, tailFull]

/-- The scheduled and plain verifiers agree after decoding and removing empty reports. -/
theorem withoutMembers : HostWithoutMembersEq := by
  intro O shape native members
  refine ⟨⟨rfl, emptyDegrees shape, emptyBound shape, emptyPolynomial native members⟩, ?_⟩
  intro claims data tr
  let first := Batching.combineClaimsProtocolSpec (Fin shape.claimCount → F128)
  let rounds := hostRoundsProtocolSpec shape []
  let last := hostTerminalProtocolSpec shape []
  obtain ⟨seed, rest, rfl⟩ : ∃ s r, tr = Generic.Transcript.append first
      (fun _ => PFunctor.FreeM.append rounds (fun _ => last)) s r :=
    ⟨_, _, (Generic.Transcript.append_split _ _ tr).symm⟩
  obtain ⟨draw, ⟨⟩⟩ := seed
  obtain ⟨body, term, rfl⟩ : ∃ b t, rest = Generic.Transcript.append rounds
      (fun _ => last) b t := ⟨_, _, (Generic.Transcript.append_split _ _ rest).symm⟩
  obtain ⟨values, reports, ⟨⟩⟩ := term
  simp only [hostToNativeTranscript, first, last, rounds, Generic.Transcript.split_append,
    emptyBatchEq, emptyBatch, nativeBatchedProtocol, emptyDecode]
  erw [Choreo.eval_bind, Choreo.eval_bind]
  erw [Batching.eval_combineClaims]
  dsimp only
  erw [Choreo.eval_bind, Choreo.eval_bind]
  erw [evalScheduled]
  dsimp only
  let w := independentGenerator (Fin shape.claimCount) F128 draw
  let decoded := decodeScheduledTranscript (nativeMaxDegree shape) (nativeMaxDegree shape)
    (degreeLeftOf (degreeSchedule shape [])) shape.rounds (w ⬝ᵥ claims) body
  obtain ⟨cs, ⟨s, f, challenges⟩, out, h⟩ : ∃ cs x o,
      ((nativeSummand O shape).sumcheck grid₂ shape.rounds Unit
        (w ⬝ᵥ claims, nativeInitialStatement native w)).eval data decoded = (cs, x, o) :=
    ⟨_, _, _, rfl⟩
  erw [h]
  refine ⟨?_, rfl, rfl, rfl⟩
  let point := pointOfChallenges shape.rounds challenges
  change (cs ++ [Choreo.VerifierCheck.mk "at most one deferral" true,
    Choreo.VerifierCheck.mk "hosted terminal" (decide (false = true ∨
      s = expectedFinalValue native members w point values reports))]).all
      Choreo.VerifierCheck.holds =
    (cs ++ [Choreo.VerifierCheck.mk "native terminal"
      (decide (s = ∑ i, w i * native.term point values i))]).all Choreo.VerifierCheck.holds
  simp [emptyExpected]

/-- The native round loop starts from the weighted true claim and respects each degree. -/
private theorem honestNativeLoop (hcodec : ScheduledCodecRecovers) (hdeg : HostDegreeScheduleEq)
    (native : NativePart O shape) (members : HostedMembers O [])
    (claims weights : Fin shape.claimCount → F128) (data : O.Data)
    (hinput : (claims, data) ∈ hostInputLanguage native members) :
    ∀ obs ∈ support (Choreo.jointRun (scheduledSumcheck (nativeSummand O shape)
        (degreeLeftOf (degreeSchedule shape [])) shape.rounds)
        (weights ⬝ᵥ claims, nativeInitialStatement native weights) data ()),
      ⟨decodeScheduledTranscript (nativeMaxDegree shape) (nativeMaxDegree shape)
          (degreeLeftOf (degreeSchedule shape [])) shape.rounds (weights ⬝ᵥ claims) obs.1,
        obs.2⟩ ∈ support (Choreo.jointRun
          ((nativeSummand O shape).sumcheck grid₂ shape.rounds)
          (weights ⬝ᵥ claims, nativeInitialStatement native weights) data ()) := by
  let p := nativePolynomial native weights data
  have hcoordinate (i : Fin shape.rounds) : p.degreeOf i ≤ shape.degrees i := by
    have hi := (hdeg native members i).2.2 weights data
    rw [emptyPolynomial, emptyDegrees] at hi
    exact hi
  have hmax (i : Fin shape.rounds) : shape.degrees i ≤ nativeMaxDegree shape :=
    Finset.le_sup (f := shape.degrees) (Finset.mem_univ i)
  have hpoly : ((nativeSummand O shape).poly (nativeInitialStatement native weights) data).val =
      polyRingEquiv.symm p := by
    change (boundedInput (nativeMaxDegree shape) p).val = _
    rw [boundedInput, dite_eq_left (fun i => (hcoordinate i).trans (hmax i))]
    rfl
  refine honestScheduled _ _ hcodec _ ?_ _ _ _ ?_ ?_
  · intro k hk
    unfold degreeLeftOf
    erw [dite_eq_left hk, emptyDegrees]
    exact ⟨shape.degrees_pos _, hmax _⟩
  · erw [Summand.mem_language, hpoly]
    simp only [CPoly.eval_equiv, ← CPoly.coe_polyRingEquiv, RingEquiv.apply_symm_apply,
      p, nativePolynomial, map_sum, _root_.map_mul, MvPolynomial.eval_C, dotProduct]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hclaim : claims i = cubeSum (native.summand i data) := hinput.1 i
    rw [hclaim, cubeSum, Finset.mul_sum]
  · intro i
    rw [hpoly, congrFun (CPoly.degreeOf_equiv (S := F128)) i, ← CPoly.coe_polyRingEquiv,
      RingEquiv.apply_symm_apply]
    unfold degreeLeftOf
    erw [dite_eq_left (by change shape.rounds - 1 - i.val < shape.rounds; omega), emptyDegrees]
    have hi : (⟨shape.rounds - 1 - (shape.rounds - 1 - i.val), by omega⟩ : Fin shape.rounds) =
        i := Fin.ext (by simp; omega)
    exact (hcoordinate i).trans_eq (congrArg shape.degrees hi.symm)

/-- A joint run of a sequential composition splits at the intermediate claim. -/
private theorem splitSupport {A B C : OracleBundle} {X Y : Type} {p q : OracleProtocolSpec}
    (first : Choreo .oracle (.base A) B Unit Unit X p)
    (last : Choreo.OracleScript X B Y C q) (w : Unit) (d : A.Data) (ok : Bool) :
    ∀ obs, obs ∈ support ((first.bind last).jointRunAux w d ok) ↔
      ∃ a ∈ support (first.jointRunAux w d ok),
        ∃ b ∈ support ((last a.2.1.1.1).jointRunAux a.2.1.2 a.2.1.1.2 a.2.2.isSome),
          obs = ⟨Generic.Transcript.append p (fun _ => q) a.1 b.1, b.2⟩ :=
  Choreo.mem_support_jointRunAux_bindPath_iff first (fun _ => last) w d ok

/-- A possible first run extends by any possible transcript of the continuation. -/
private theorem appendHonest {A B C : OracleBundle} {X Y : Type} {p q : OracleProtocolSpec}
    (first : Choreo .oracle (.base A) B Unit Unit X p)
    (last : Choreo.OracleScript X B Y C q) (w : Unit) (d : A.Data) (ok : Bool)
    (a) (ha : a ∈ support (first.jointRunAux w d ok)) (tr : OracleTranscript q)
    (hb : ∃ b ∈ support ((last a.2.1.1.1).jointRunAux a.2.1.2 a.2.1.1.2 a.2.2.isSome),
      b.1 = tr) :
    ∃ obs ∈ support ((first.bind last).jointRunAux w d ok),
      obs.1 = Generic.Transcript.append p (fun _ => q) a.1 tr := by
  obtain ⟨b, hb, rfl⟩ := hb
  exact ⟨_, (splitSupport first last w d ok _).mpr ⟨a, ha, b, hb, rfl⟩, rfl⟩

/-- With true inputs, decoding preserves the coefficient draw, every round and the report. -/
theorem withoutMembersHonest :
    ScheduledCodecRecovers → HostDegreeScheduleEq → HostWithoutMembersHonestTranscript := by
  intro hcodec hdeg O shape native members claims data hinput run hrun
  rw [emptyBatchEq] at hrun
  unfold Choreo.jointRun emptyBatch at hrun
  erw [splitSupport] at hrun
  obtain ⟨draw, hdraw, body, hbody, rfl⟩ := hrun
  have hdrawCopy := hdraw
  simp only [Batching.combineClaims, Choreo.withInputOracles, Choreo.jointRunAux_challenge,
    Choreo.jointRunAux_finish, simulateQ_pure, pure_bind, mem_support_bind_iff,
    mem_support_pure_iff, Choreo.VerifierComp.eval_monadPure, OracleMap.weaken,
    Choreo.PrefixOf.map, OracleMap.comp, OracleMap.id, Function.comp_apply,
    List.all_nil, Bool.and_true, ite_true] at hdraw
  obtain ⟨seed, _, rfl⟩ := hdraw
  dsimp only at hbody
  erw [splitSupport] at hbody
  obtain ⟨rounds, hrounds, term, hterm, rfl⟩ := hbody
  let weights := independentGenerator (Fin shape.claimCount) F128 seed
  have hplain := honestNativeLoop hcodec hdeg native members claims weights data hinput
    rounds hrounds
  obtain ⟨tr, ⟨⟨⟨s, f, challenges⟩, out⟩, ⟨⟩⟩, verdict⟩ := rounds
  simp only [Choreo.withInputOracles, Choreo.jointRunAux_send, Choreo.liftUnif_pure,
    pure_bind, mem_support_bind_iff, Choreo.support_simulateQ_liftChalMessage,
    mem_support_pure_iff, OracleMap.weaken, Choreo.PrefixOf.map, OracleMap.comp,
    OracleMap.id, Function.comp_apply, tailFull] at hterm
  obtain ⟨_, _, rfl⟩ := hterm
  unfold hostToNativeTranscript
  dsimp only
  erw [Generic.Transcript.split_append]
  dsimp only
  erw [Generic.Transcript.split_append]
  dsimp only
  erw [emptyDecode]
  unfold Choreo.jointRun nativeBatchedProtocol
  refine appendHonest _ _ _ _ _ _ hdrawCopy _ ?_
  dsimp only
  refine appendHonest _ _ _ _ _ _ hplain _ ?_
  dsimp only
  unfold Choreo.withInputOracles
  erw [Choreo.jointRunAux_send, Choreo.liftUnif_pure, pure_bind]
  dsimp only
  erw [Choreo.jointRunAux_finish, simulateQ_pure, pure_bind]
  simp only [mem_support_pure_iff, exists_eq_left]
  rfl

end BinaryJoltQed.Piop.Hosted
