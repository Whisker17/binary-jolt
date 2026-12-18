import BinaryJoltQed.Piop.Integer.Bridge.Proofs.SoundnessTree
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.MirrorWindow
import ArkLib.ProofSystem.Batching.Generator
import BinaryJoltQed.Piop.Integer.Bridge.ConfiguredStatements
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Record
import BinaryJoltQed.Piop.Hosted.Proofs.Statements
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Statements
import BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Mirror
import ArkLib.Interactive.Choreo.Completeness
import ArkLib.Interactive.Choreo.CompletenessError
import ArkLib.Interactive.Choreo.Knowledge
import ArkLib.Interactive.Choreo.Soundness

/-!
# The joint bytecode batch and its late port draws

The bytecode batch includes the integer and port members. The soundness bound accounts for the
two parameter draws before the shared Sum-check.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge.HostProofs

open scoped ENNReal Interactive.Choreo.ProtocolNotation
open Interactive Interaction Hosted Verifier.Transcript Reduce.Ports Memory.Bytecode
open OracleComp

variable {O : OracleBundle}

/-- Taking a cube sum does not depend on how we identify a member's shape. -/
private lemma sum_cast {s t : MemberShape} (h : s = t) (m : HostedMember O s)
    (data : O.Data) :
    cubeSum (((congrArg (HostedMember O) h.symm).mpr m : HostedMember O t).summand data) =
      cubeSum (m.summand data) := by
  subst t
  rfl

/-- Transport to the public windows preserves the ordered list of targets. -/
private lemma listed_targets (claims : List (HostedClaim O)) {shapes : List MemberShape}
    (eq : claimShapes claims = shapes) :
    List.ofFn (eq ▸ claimTargets claims : Fin shapes.length → F128) =
      claims.map HostedClaim.target := by
  subst shapes
  conv_rhs => rw [← List.ofFn_get claims, List.map_ofFn]
  exact (List.ofFn_congr (show claims.length = (claimShapes claims).length by
    simp [claimShapes]) (fun i => (claims.get i).target)).symm

/-- Indexing the port claims by the public windows checks each sum exactly once. -/
private lemma indexed_sums (claims : List (HostedClaim O)) {shapes : List MemberShape}
    (eq : claimShapes claims = shapes) (data : O.Data) :
    (∀ i, (eq ▸ claimTargets claims : Fin shapes.length → F128) i =
      cubeSum (((eq ▸ claimMembers claims : HostedMembers O shapes) i).summand data)) ↔
    ∀ c ∈ claims, c.target = cubeSum (c.member.summand data) := by
  subst shapes
  have value (i : Fin (claimShapes claims).length) :
      cubeSum ((claimMembers claims i).summand data) =
        cubeSum ((claims[i.val]'(by simpa [claimShapes] using i.isLt)).member.summand data) := by
    have hs : (claims[i.val]'(by simpa [claimShapes] using i.isLt)).shape =
        (claimShapes claims).get i := by
      change _ = (claimShapes claims)[i.val]
      unfold claimShapes
      rw [List.getElem_map]
    exact sum_cast hs _ data
  simp only [value]
  constructor
  · intro h c hc
    obtain ⟨j, rfl⟩ := List.mem_iff_get.mp hc
    exact h ⟨j.val, by simp [claimShapes]⟩
  · intro h i
    exact h _ (List.getElem_mem _)

/-- A preceding record shifts the port outputs but leaves the targets and sums unchanged. -/
private lemma port_input (schedule : PortSchedule O)
    (parameters : ParameterOutput schedule.geometry) (data : O.Data) (preceding : ℕ) :
    (∀ i, schedule.targets parameters i =
      cubeSum ((schedule.members parameters preceding i).summand data)) ↔
    (parameters, data) ∈ schedule.outputLanguage := by
  let claims := portMemberClaims (O := O) schedule.geometry schedule.reads schedule.tables
    parameters.1 parameters.2 preceding
  have shapes : claimShapes claims = schedule.shapes := by
    rw [← schedule.shapes_eq parameters.1 parameters.2]
    simp only [claims, claimShapes, portShapes, portMemberClaims, List.map_flatMap, List.map_map,
      Function.comp_def, hostedClaim]
  have targets : schedule.targets parameters =
      (shapes ▸ claimTargets claims : Fin schedule.shapes.length → F128) := by
    apply List.ofFn_injective
    rw [listed_targets, PortSchedule.targets]
    have listed := listed_targets (portMemberClaims (O := O) schedule.geometry schedule.reads
      schedule.tables parameters.1 parameters.2) (schedule.shapes_eq parameters.1 parameters.2)
    refine listed.trans ?_
    simp only [claims, portMemberClaims, List.map_flatMap, List.map_map, Function.comp_def,
      hostedClaim]
  rw [targets]
  refine (indexed_sums claims shapes data).trans ?_
  simp only [claims, PortSchedule.outputLanguage, parameterOutputLanguage, Set.mem_ofPred,
    portMemberClaims, List.forall_mem_flatMap, List.forall_mem_map]
  rfl

/-- The first target is native. In the live branch the record target precedes all port targets. -/
theorem bytecode_parameters_iff : BytecodeParametersIff := by
  intro O schedule batch input coefficients draws data parameters native
  simp only [hostInputLanguage, Set.mem_ofPred_eq, BytecodeBatch.claims]
  have hAppend (i : Fin batch.shapes.length) := Fin.append_right
    ![configuredInputClaim batch.admitted batch.bytecode batch.occupancy input.native coefficients]
    (batch.targetsAt input.record parameters) i
  refine and_congr ?_ ?_
  · exact ⟨fun h => h ⟨0, Nat.zero_lt_one⟩, fun h i => by
      have hi : i = (0 : Fin 1) := Fin.eq_zero i
      subst i
      exact h⟩
  · have hs : (∀ member : Fin batch.shapes.length,
          Fin.append ![configuredInputClaim batch.admitted batch.bytecode batch.occupancy
            input.native coefficients] (batch.targetsAt input.record parameters)
             (Fin.natAdd batch.shape.claimCount member) =
             cubeSum ((batch.members input parameters member).summand data)) ↔
          (∀ member, batch.targetsAt input.record parameters member =
             cubeSum ((batch.members input parameters member).summand data)) :=
      forall_congr' fun i => iff_of_eq (congrArg (· = _) (hAppend i))
    refine hs.trans ?_
    clear hs hAppend
    cases schedule with
    | portsOnly host =>
      exact (port_input host.schedule parameters data 0).trans (and_iff_right trivial).symm
    | live host =>
      have recordEq := congrArg cubeSum (recordMember_summand host.view host.certificate
        host.weights (prefixHead wordBits input.native.base.points.x) input.native.base.points.r₃
          host.draws data)
      rw [← port_input _ _ _ 1]
      constructor
      · intro hs
        refine ⟨?_, fun i => hs i.succ⟩
        have h := hs ⟨0, Nat.zero_lt_succ _⟩
        exact h.trans recordEq
      · rintro ⟨hr, hp⟩ i
        refine Fin.cases ?_ (fun j => hp j) i
        exact Eq.trans hr recordEq.symm

open MvPolynomial
open BinaryJoltQed.Protocol (EvalContext)

/-- The bridge table and the configured bytecode language use the same equality kernel. -/
private lemma eval_as_mle {n : ℕ} (p : Fin n → F128) (t : Fin (2 ^ n) → F128) :
    eval p (Bridge.tableExtension t) = EvalContext.mleAt p t := by
  rw [eval_tableExtension]
  refine Finset.sum_congr rfl fun k _ => congrArg (· * t k) ?_
  refine Finset.prod_congr rfl fun i _ => ?_
  simp only [Protocol.bits, CharTwo.sub_eq_add]
  split <;> simp [add_right_comm (1 : F128) _ 1, CharTwo.add_self_eq_zero]

/-- The final-row indicator is its own multilinear extension. -/
private lemma final_indicator {a n : ℕ} (pub : Protocol.Tables.PublicRows a n)
    (p : Fin n → F128) (κ : F128) :
    EvalContext.mleAt p (fun k => κ * eqFinalOf pub (Protocol.bits k)) =
      κ * eqFinalOf pub p := by
  unfold EvalContext.mleAt eqFinalOf
  cases pub.finalRow with
  | none => simp
  | some f =>
    simp [Protocol.eq_bits, mul_ite, mul_comm]

variable (batch : BytecodeBatch O) (input : batch.Input)
  (coefficients : Fin batch.coefficientCount → F128)

/-- Each term of the address polynomial is a product of two multilinear extensions. -/
private lemma native_uncapped (data : O.Data) (i : Fin batch.shape.claimCount) :
    (batch.native input coefficients).summand i data = batch.polynomial input coefficients data := by
  refine ite_eq_left fun j => ?_
  refine (degreeOf_sum_le _ _ _).trans (Finset.sup_le fun term _ => ?_)
  exact (degreeOf_mul_le j _ _).trans
    (Nat.add_le_add (degreeOf_tableExtension _ _) (degreeOf_tableExtension _ _))

/-- The native cube sum is the sum over the configured program rows. -/
private lemma native_sum (data : O.Data) (i : Fin batch.shape.claimCount) :
    cubeSum ((batch.native input coefficients).summand i data) =
      ∑ k, ∑ term,
        (configuredFactors batch.admitted batch.bytecode batch.occupancy input.native.base.points
          coefficients 1 (batch.trace data) term).1 k *
        (configuredFactors batch.admitted batch.bytecode batch.occupancy input.native.base.points
          coefficients 1 (batch.trace data) term).2 k := by
  rw [native_uncapped]
  change cubeSum (batch.polynomial input coefficients data) = _
  rw [cubeSum_eq_sum]
  simp only [BytecodeBatch.polynomial, map_sum, map_mul, eval_tableExtension_vertex]

/-- The configured address opening accounts for the five fetched groups, leaving membership. -/
private lemma native_terms : NativeTermsAgree (batch.native input coefficients) := by
  intro data p i
  change Fin batch.admitted.logKBytecode → F128 at p
  rw [native_uncapped]
  change configuredTerminalValue _ _ _ _ 1 (configuredAddressClaimAt _ _ _
    input.native.base.points coefficients p (batch.trace data)) p =
    eval p (batch.polynomial input coefficients data)
  simp only [BytecodeBatch.polynomial, map_sum, map_add, map_mul, eval_as_mle, Fintype.sum_option,
    configuredFactors, configuredTerminalValue, terminalValueOf, configuredAddressClaimAt,
    one_mul, final_indicator]
  rw [add_comm]
  congr 2
  simp only [EvalContext.mleAt, configuredLaneSumTable, Finset.mul_sum]
  rw [Finset.sum_comm]

/-- Transport the port terminal theorem to the public schedule. -/
private lemma port_terms (schedule : PortSchedule O)
    (parameters : ParameterOutput schedule.geometry) {shape : NativeShape}
    (native : NativePart O shape) : MemberTermsAgree native (schedule.members parameters) := by
  have h := port_member_terms_agree schedule.geometry schedule.reads schedule.tables
    parameters.1 parameters.2 native
  exact (schedule.shapes_eq parameters.1 parameters.2).rec
    (motive := fun shapes e => MemberTermsAgree native
      (e ▸ portMembers (O := O) schedule.geometry schedule.reads schedule.tables
        parameters.1 parameters.2 : HostedMembers O shapes)) h

/-- The record occupies the first output block. Each port terminal reads its family's
block one position later, at the same point of the combined host. -/
private lemma following_terms (schedule : PortSchedule O)
    (parameters : ParameterOutput schedule.geometry) {shape : NativeShape}
    (native : NativePart O shape) (record : HostedClaim O) :
    let shapes := record.shape :: schedule.shapes
    let members : HostedMembers O shapes :=
      Fin.cases (motive := fun i => HostedMember O (shapes.get i))
        record.member (schedule.members parameters 1)
    ∀ i : Fin schedule.shapes.length, ∀ data (point : Fin (hostRounds shape shapes) → F128),
      (members i.succ).expectedFinalClaim (hostView shape shapes point
        (native.values data (tailPoint shape.rounds point))
        (honestMemberOutputs shape members data point) i.succ) =
        eval (tailPoint (shapes.get i.succ).windowLength point) ((members i.succ).summand data) := by
  let claims := portMemberClaims (O := O) schedule.geometry schedule.reads schedule.tables
    parameters.1 parameters.2 1
  have shapes : claimShapes claims = schedule.shapes := by
    rw [← schedule.shapes_eq parameters.1 parameters.2]
    simp only [claims, claimShapes, portShapes, portMemberClaims, List.map_flatMap, List.map_map,
      Function.comp_def, hostedClaim]
  have reads : schedule.reads = pointerReads schedule.geometry := by
    funext f
    cases schedule.reads f
    rfl
  have agree := port_terms_after_records schedule.geometry schedule.tables parameters.1
    parameters.2 native [record]
  rw [← reads] at agree
  have cons : claimMembers (record :: claims) =
      Fin.cases (motive := fun i => HostedMember O ((record.shape :: claimShapes claims).get i))
        record.member (claimMembers claims) := by
    funext i
    cases i using Fin.cases <;> rfl
  have transfer (ss : List MemberShape) (eq : claimShapes claims = ss) :
      let windows := record.shape :: ss
      let members : HostedMembers O windows :=
        Fin.cases (motive := fun i => HostedMember O (windows.get i))
          record.member (eq ▸ claimMembers claims : HostedMembers O ss)
      ∀ i : Fin ss.length, ∀ data (point : Fin (hostRounds shape windows) → F128),
        (members i.succ).expectedFinalClaim (hostView shape windows point
          (native.values data (tailPoint shape.rounds point))
          (honestMemberOutputs shape members data point) i.succ) =
          eval (tailPoint (windows.get i.succ).windowLength point)
            ((members i.succ).summand data) := by
    subst ss
    intro windows members i data point
    have h := agree i.succ (Nat.succ_pos _) data point
    dsimp only [batchClaims, List.singleton_append] at h
    erw [cons] at h
    exact h
  exact transfer _ shapes

/-- Agreement and the absence of deferrals hold on both bytecode schedules. -/
private lemma batch_terms (s : BytecodeSchedule O)
    (x : s.batch.Input) (γ : Fin s.batch.coefficientCount → F128)
    (params : ParameterOutput s.batch.schedule.geometry) :
    TermsAgree (s.batch.native x γ) (s.batch.members x params) ∧
      deferralCount s.batch.shapes ≤ 1 := by
  have noDeferral : deferralCount s.batch.schedule.shapes = 0 := by
    rw [← s.batch.schedule.shapes_eq params.1 params.2]
    exact port_members_no_deferral _ _ _ _ _
  refine ⟨⟨native_terms _ _ _, ?_⟩, ?_⟩
  · cases s with
    | portsOnly host => exact port_terms host.schedule params _
    | live host =>
      intro i
      refine Fin.cases ?_ (fun j => ?_) i
      · intro _ data point
        exact record_terminal host.view host.certificate host.weights
          (prefixHead wordBits x.native.base.points.x) x.native.base.points.r₃
          host.draws data (tailPoint _ point) _ rfl rfl
      · intro _ data point
        let record : HostedClaim O := ⟨_, recordMember host.view host.certificate host.weights
          (prefixHead wordBits x.native.base.points.x) x.native.base.points.r₃ host.draws, 0⟩
        exact following_terms host.schedule params (host.batch.native x γ) record j data point
  · cases s with
    | portsOnly host => exact noDeferral.le.trans (by decide)
    | live host =>
      change deferralCount (recordShape host.view host.certificate :: host.ports) ≤ 1
      change deferralCount host.ports = 0 at noDeferral
      simpa [deferralCount, recordShape] using noDeferral.le.trans (by decide : 0 ≤ 1)

/-- Every possible transcript draw has positive probability under the uniform sampler. -/
private lemma draw_support : {p : OracleProtocolSpec} → (u : Choreo.UniformChallenges p) →
    ∀ i, support (u.draw i) = Set.univ
  | _, .done, i => i.val.elim
  | _, .message _ _, ⟨.inl _, h⟩ => nomatch h
  | _, .message _ next, ⟨.inr ⟨x, n⟩, h⟩ => draw_support (next x) ⟨n, h⟩
  | _, .oracle _ _ _, ⟨.inl _, h⟩ => nomatch h
  | _, .oracle _ _ next, ⟨.inr ⟨⟨⟩, n⟩, h⟩ => draw_support next ⟨n, h⟩
  | _, @Choreo.UniformChallenges.challenge C _inst _ _, ⟨.inl _, _⟩ =>
    support_uniformSample C
  | _, @Choreo.UniformChallenges.challenge _ _ _ next, ⟨.inr ⟨⟨⟩, n⟩, h⟩ =>
    draw_support next ⟨n, h⟩

/-- Zero completeness error under full-support challenges implies pointwise completeness. -/
private lemma perfect_of_complete {p : OracleProtocolSpec} [u : Choreo.HasUniformChallenges p]
    {A B : Type} (s : Choreo.OracleScript A O B O p Unit Unit)
    {l : Set ((A × O.Data) × Unit)} {r : Set ((B × O.Data) × Unit)}
    (hc : ∀ oracle, (Choreo.oracleReduction s).completeness oracle l r 0) :
    Choreo.PerfectlyComplete s l r := by
  let : MeasurableSpace (Outcome oracleRoles p (fun _ => OracleVerifier.Output B O × Unit)
    (OracleVerifier.Output B O)) := ⊤
  let draw : QueryImpl (challengeSpec oracleRoles p) ProbComp := ⟨u.uniform.draw⟩
  intro x w hx obs hobs
  have h := hc (.ofStateless draw) x w hx
  change 1 - 0 ≤ 𝒟[(StatefulOracle.ofStateless draw).experiment
    ((Choreo.oracleReduction s).runOutcome x.1 x.2 w)] _ at h
  rw [tsub_zero, Choreo.oracleReduction_runOutcome_eq_jointRun, ← prEvent_eq_evalDist_of_discrete,
    experiment_ofStateless] at h
  have he := (OracleComp.prEvent_eq_one_iff _ _).mp (le_antisymm (prEvent_le_one _) h) obs
  rw [support_simulateQ_of_support_eq_univ] at he
  · obtain ⟨out, hv, heq, hout⟩ := OutputJudgement.ofPair_honest_iff.mp (he hobs)
    subst out
    exact ⟨hv, hout⟩
  · rintro (i | i)
    · simp
    · exact draw_support u.uniform i

/-- Evaluation after fixing a block of coordinates is evaluation at the combined point. -/
private lemma eval_blocks {m n : ℕ} (x : Fin m → F128) (y : Fin n → F128)
    (p : MvPolynomial (Fin m ⊕ Fin n) F128) :
    eval (Sum.elim x y) p = eval y (aeval (Sum.elim (fun i => C (x i)) X) p) := by
  rw [aeval_eq_bind₁]
  refine Eq.trans ?_ (eval₂Hom_bind₁ (RingHom.id F128) y _ p).symm
  apply congrArg (fun g => eval g p)
  funext i
  cases i <;> simp

/-- Evaluating the residual at the remaining coordinates specializes the cycle residual. -/
private lemma mirror_eval (a : Verifier.Admitted) (bits : BitTable a)
    (c : Fin (Protocol.Layout.constraintChunks a.widths).length) (r : Fin a.logT → F128)
    (p : Fin a.logKBytecode → F128) :
    mirrorResidualAt a bits c r p =
      eval (fun i => addressCoordinate p (chunkOffset a.widths c + i.val))
        (mirrorResidualAtCycle a bits c r) := by
  exact eval_blocks _ _ _

/-- Fixing symbolic variables in a scheduled Sum-check preserves the original oracles. -/
private lemma rounds_data (s : NativeShape) (ms : List MemberShape) (d : ℕ → ℕ) (n : ℕ)
    (x : F128 × (hostSummand O s ms).Stmt n) (data : O.Data)
    (tr : OracleTranscript (scheduledSumcheckProtocolSpec (hostDegreeBound s ms) d n)) :
    ((scheduledSumcheck (hostSummand O s ms) d n Unit x).eval data tr).2.2 = data := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rcases tr with ⟨msg, ch, tr⟩
    let step := (hostSummand O s ms).roundWith ![0, 1]
      (scheduledCodec (hostDegreeBound s ms) (d n)) n Unit x
    let tail := scheduledSumcheck (hostSummand O s ms) d n Unit
    have h := Choreo.eval_bind step tail data ⟨msg, ch, ⟨⟩⟩ tr
    exact (congrArg (fun z => z.2.2) h).trans (ih (step.eval data ⟨msg, ch, ⟨⟩⟩).2.1 tr)

/-- The host does not change the committed tables. -/
private lemma host_data {s : NativeShape} {ms : List MemberShape}
    (native : NativePart O s) (members : HostedMembers O ms) (claims) (data : O.Data)
    (tr : OracleTranscript (hostProtocolSpec s ms)) :
    ((hostProtocol native members claims).eval data tr).2.2 = data := by
  unfold hostProtocol
  rw [← Generic.Transcript.append_split
    (Batching.combineClaimsProtocolSpec (Fin (s.claimCount + ms.length) → F128))
    (fun _ => PFunctor.FreeM.append (hostRoundsProtocolSpec s ms)
      fun _ => hostTerminalProtocolSpec s ms) tr, Choreo.eval_bind]
  generalize Generic.Transcript.split _ _ tr = parts
  rcases parts with ⟨⟨weights, ⟨⟩⟩, rest⟩
  rw [← Generic.Transcript.append_split (hostRoundsProtocolSpec s ms)
    (fun _ => hostTerminalProtocolSpec s ms) rest]
  dsimp only
  erw [Choreo.eval_bind]
  dsimp only
  generalize Generic.Transcript.split _ _ rest = parts
  rcases parts with ⟨tr₁, v, w, ⟨⟩⟩
  exact rounds_data (O := O) s ms (degreeLeftOf (degreeSchedule s ms)) _ _ data tr₁

/-- Repackage the host opening with both of the parameter draws. -/
private def pack (params : ParameterOutput batch.schedule.geometry) :
    Choreo.OracleScript (HostOutput batch.shape batch.shapes) O batch.Output O
      OracleProtocolSpec.done Unit Unit :=
  protocol
    input result, oracles data
    output (input, coefficients, params, result), oracles data

/-- The host continuation after both parameter draws. -/
private def afterParams (params : ParameterOutput batch.schedule.geometry) :=
  (hostProtocol (batch.native input coefficients) (batch.members input params)
    (batch.claims input coefficients params)).bind (pack batch input coefficients params)

/-- The joint opening also proves the configured address claim and all mirror evaluations. -/
private lemma pack_output (params : ParameterOutput batch.schedule.geometry)
    (hp : params.1 = input.ports) (data : O.Data)
    (hm : BytecodeMirrorsVanish batch.admitted (batch.trace data) input.native.base.points.r₃)
    (out : HostOutput batch.shape batch.shapes)
    (ho : (out, data) ∈ hostOutputLanguage (batch.native input coefficients)
      (batch.members input params)) :
    ((input, coefficients, params, out), data) ∈ batch.outputLanguage := by
  refine ⟨⟨congrFun ho.1 ⟨0, Nat.zero_lt_one⟩, ?_⟩, hp, ho⟩
  intro c hc
  rw [mirror_eval]
  exact (congrArg (eval _) (hm c hc)).trans (map_zero _)

/-- For any fixed parameters, the honest host run has a valid packed output. -/
private lemma afterParams_complete (s : BytecodeSchedule O) (x : s.batch.Input)
    (data : O.Data) (h : (x, data) ∈ s.batch.inputLanguage)
    (γ : Fin s.batch.coefficientCount → F128)
    (draws : ParameterDraws s.batch.schedule.geometry) :
    ∀ w obs, obs ∈ support ((afterParams s.batch x γ (x.ports, draws)).jointRunAux w data true) →
      obs.2.2 = some obs.2.1.1 ∧ obs.2.1.1 ∈ s.batch.outputLanguage := by
  intro w obs hobs
  let params : ParameterOutput s.batch.schedule.geometry := (x.ports, draws)
  let n := s.batch.native x γ
  let ms := s.batch.members x params
  let c := s.batch.claims x γ params
  have hc : (c, data) ∈ hostInputLanguage n ms := by
    refine (bytecode_parameters_iff s x γ draws data).mpr ⟨?_, h.2.1, h.2.2 draws⟩
    rw [native_sum]
    exact h.1.2.1 γ
  obtain ⟨hterms, hd⟩ := batch_terms s x γ params
  have hh := perfect_of_complete (hostProtocol n ms) (host_complete n ms hterms hd)
  obtain ⟨a, ha, b, hb, he⟩ := Choreo.support_jointRunAux_bindPath
    (p₂ := fun _ => OracleProtocolSpec.done) (hostProtocol n ms c)
    (fun _ => pack s.batch x γ params) w data true obs hobs
  obtain ⟨hv, hout⟩ := hh (c, data) w hc a ha
  have hdata : a.2.1.1.2 = data :=
    (congrArg Prod.snd (Choreo.jointRunAux_claim_eq_evalClaim
      (hostProtocol n ms c) w data true a ha)).trans (host_data n ms c data a.1)
  rw [hv, Option.isSome_some] at hb
  simp only [pack, Choreo.withInputOracles, Choreo.jointRunAux_finish,
    mem_support_pure_iff] at hb
  subst b
  rw [he]
  refine ⟨rfl, pack_output _ _ _ _ rfl _ ?_ _ hout⟩
  change BytecodeMirrorsVanish _ (s.batch.trace a.2.1.1.2) _
  rw [hdata]
  exact h.1.2.2

/-- The parameter draw keeps the upstream claims and tables on every transcript.
The honest verifier also accepts every result of the draw. -/
private def PreservesPorts {g : PortGeometry} {p : OracleProtocolSpec}
    (script : Choreo.OracleScript (PortInput g) O (ParameterOutput g) O p Unit Unit)
    (x : PortInput g) (data : O.Data) : Prop :=
  (∀ tr, ((script x).eval data tr).2.1.1 = x ∧ ((script x).eval data tr).2.2 = data) ∧
    ∀ w obs, obs ∈ support ((script x).jointRunAux w data true) →
      obs.2.1.1.1.1 = x ∧ obs.2.1.1.2 = data ∧ obs.2.2.isSome = true

/-- Selecting a branch of the parameter protocol preserves both evaluation and honest runs. -/
private lemma preserves_cast {g : PortGeometry} {p q : OracleProtocolSpec} (same : p = q)
    {castSpec : Choreo.OracleScript (PortInput g) O (ParameterOutput g) O p Unit Unit =
      Choreo.OracleScript (PortInput g) O (ParameterOutput g) O q Unit Unit}
    {script : Choreo.OracleScript (PortInput g) O (ParameterOutput g) O q Unit Unit}
    {x : PortInput g} {data : O.Data} (valid : PreservesPorts script x data) :
    PreservesPorts (castSpec.mpr script) x data := by
  subst q
  exact valid

/-- A nonempty schedule draws one vector. The empty schedule returns the same claims directly. -/
private lemma phase_preserves (g : PortGeometry) (occupied : Bool)
    (x : PortInput g) (data : O.Data) :
    PreservesPorts (portPhase (O := O) g occupied) x data := by
  cases occupied
  · refine ⟨fun _ => ⟨rfl, rfl⟩, fun w obs h => ?_⟩
    obtain rfl := (mem_support_pure_iff _ _).mp h
    exact ⟨rfl, rfl, rfl⟩
  · simp only [portPhase, portPhaseSpec, parameterProtocol]
    split <;> rename_i empty
    · apply preserves_cast (p := parameterProtocolSpec g) (q := OracleProtocolSpec.done)
        (by simp [parameterProtocolSpec, empty])
      refine ⟨fun _ => ⟨rfl, rfl⟩, fun w obs h => ?_⟩
      obtain rfl := (mem_support_pure_iff _ _).mp h
      exact ⟨rfl, rfl, rfl⟩
    · apply preserves_cast (p := parameterProtocolSpec g)
        (q := OracleProtocolSpec.challenge (ParameterDraws g) OracleProtocolSpec.done)
        (by simp [parameterProtocolSpec, empty])
      refine ⟨fun _ => ⟨rfl, rfl⟩, fun w obs h => ?_⟩
      simp only [Choreo.jointRunAux, mem_support_bind_iff,
        Choreo.support_simulateQ_liftChalChallenge, mem_support_pure_iff] at h
      obtain ⟨_, _, _, rfl, rfl⟩ := h
      exact ⟨rfl, rfl, rfl⟩

/-- Halt, native, record and port validity imply honest success for every choice of draws. -/
theorem bytecode_host_complete : BytecodeHostComplete := by
  intro O s batch oracle
  refine Choreo.PerfectlyComplete.completeness ?_ oracle
  rintro ⟨x, data⟩ w h obs hobs
  have hh : configuredHaltCheck batch.admitted batch.bytecode = true := h.1.1
  simp only [Choreo.jointRun, BytecodeBatch.run, Choreo.jointRunAux_check,
    Choreo.jointRunAux_challenge, Choreo.support_simulateQ_liftChalChallenge,
    mem_support_bind_iff, mem_support_pure_iff, hh, decide_true, Bool.and_true] at hobs
  obtain ⟨γ, _, a, ha, rfl⟩ := hobs
  obtain ⟨b, hb, c, hc, he⟩ := Choreo.support_jointRunAux_bindPath
    (m := .oracle) (p₂ := fun _ => PFunctor.FreeM.append (hostProtocolSpec batch.shape batch.shapes)
      fun _ => OracleProtocolSpec.done)
    (portPhase (O := O) batch.schedule.geometry batch.schedule.occupied x.ports)
    (fun _ => afterParams batch x γ) w data true a ha
  obtain ⟨hx, hd, hv⟩ := (phase_preserves _ _ _ data).2 w b hb
  have heq : b.2.1.1.1 = (x.ports, b.2.1.1.1.2) := Prod.ext hx rfl
  rw [hd, hv, heq] at hc
  change a.2.2 = some a.2.1.1 ∧ a.2.1.1 ∈ batch.outputLanguage
  rw [he]
  exact afterParams_complete s x data h γ _ _ c hc

open scoped ProbabilityTheory
open CoreDefinitions ProbabilityTheory

/-- The difference tested at the native coefficient draw. -/
private def discrepancy (data : O.Data) (γ : Fin batch.coefficientCount → F128) : F128 :=
  configuredInputClaim batch.admitted batch.bytecode batch.occupancy input.native γ -
    cubeSum ((batch.native input γ).summand ⟨0, Nat.zero_lt_one⟩ data)

-- Expand the five bytecode groups and normalize the coefficient identity in each one.
set_option maxHeartbeats 600000 in
/-- Both sides of the native identity are linear in every coefficient, including added draws. -/
private lemma discrepancy_linear (data : O.Data) (x y : Fin batch.coefficientCount → F128)
    (t : F128) :
    discrepancy batch input data (x + t • y) =
      discrepancy batch input data x + t * discrepancy batch input data y := by
  have hbase (i : Protocol.BytecodeChallenge) :
      bytecodeCoefficient (nativeCoefficients (x + t • y)) i =
        bytecodeCoefficient (nativeCoefficients x) i +
          t * bytecodeCoefficient (nativeCoefficients y) i := by
    cases i <;> simp [bytecodeCoefficient, Verifier.Stages.Memory.Bytecode.coeff, nativeCoefficients]
  have hadded (i : ℕ) :
      addedCoefficient (x + t • y) i = addedCoefficient x i + t * addedCoefficient y i := by
    unfold addedCoefficient
    split <;> simp
  have hadv : adviceCoefficient batch.bytecode batch.occupancy (x + t • y) =
      adviceCoefficient batch.bytecode batch.occupancy x +
        t * adviceCoefficient batch.bytecode batch.occupancy y := by
    unfold adviceCoefficient
    split <;> simp [hadded]
  have hstr : straddleCoefficient batch.bytecode batch.occupancy (x + t • y) =
      straddleCoefficient batch.bytecode batch.occupancy x +
        t * straddleCoefficient batch.bytecode batch.occupancy y := by
    unfold straddleCoefficient
    split <;> simp [hadded]
  simp only [discrepancy, native_sum, mul_sub, sub_add_sub_comm]
  congr 1
  · simp only [configuredInputClaim, inputClaimOf, hbase, hadv, hstr]
    ring
  · simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun term _ => ?_
    cases term with
    | none => simp only [configuredFactors, hbase]; ring
    | some e =>
      cases e <;> simp only [configuredFactors, configuredFoldTable, routerAddedTable, hbase,
        hadv, hstr, one_mul, EvalContext.p, EvalContext.aReg, EvalContext.factorPoint_eq_slice,
        bytecodeContext] <;> ring

/-- A nonzero discrepancy is orthogonal to the independent coefficient draw with probability 1/q. -/
private lemma discrepancy_bound (data : O.Data)
    (hne : ¬ ConfiguredReadAddressIdentity batch.admitted batch.bytecode batch.occupancy
      input.native (batch.trace data)) :
    Pr{let γ ← $ᵗ (Fin batch.coefficientCount → F128)}[discrepancy batch input data γ = 0] ≤
      (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  let f : (Fin batch.coefficientCount → F128) →ₗ[F128] F128 :=
    { toFun := discrepancy batch input data
      map_add' := fun x y => by simpa using discrepancy_linear batch input data x y 1
      map_smul' := fun t y => by
        have h := discrepancy_linear batch input data 0 y t
        have hzero : discrepancy batch input data 0 = 0 := by
          simpa using (discrepancy_linear batch input data 0 0 1).symm
        simpa [hzero] using h }
  let e := fun i => f (Pi.basisFun F128 (Fin batch.coefficientCount) i)
  have he (γ) : discrepancy batch input data γ = γ ⬝ᵥ e := by
    change f γ = γ ⬝ᵥ e
    have h := congrArg f ((Pi.basisFun F128 (Fin batch.coefficientCount)).sum_repr γ)
    simpa only [map_sum, map_smul, Pi.basisFun_repr, smul_eq_mul, dotProduct, e] using h.symm
  have hn : e ≠ 0 := by
    intro hz
    apply hne
    intro γ
    have h := he γ
    rw [hz, dotProduct_zero, discrepancy, native_sum] at h
    exact sub_eq_zero.mp h
  simp only [he]
  exact (prob_dotProduct_independentGenerator_eq_zero e hn).le.trans (by rw [one_div])

open Protocol.Layout

/-- All digits of a bytecode chunk occur before the end of the bytecode address. -/
private lemma chunk_inside (a : Verifier.Admitted)
    (c : Fin (constraintChunks a.widths).length) (hc : MirroredBytecodeChunk a.widths c) :
    chunkOffset a.widths c + ((constraintChunks a.widths)[c]).2 ≤ a.logKBytecode := by
  have prefix_le (xs : List (ℕ × ℕ)) (i : ℕ) (hi : i < xs.length) :
      ((xs.take i).map Prod.snd).sum + xs[i].2 ≤ (xs.map Prod.snd).sum := by
    induction xs generalizing i with
    | nil => simp at hi
    | cons x xs ih =>
      cases i with
      | zero => simp
      | succ i =>
        simpa only [List.take_succ_cons, List.map_cons, List.sum_cons, add_assoc,
          List.getElem_cons_succ, add_le_add_iff_left] using
          Nat.add_le_add_left (ih i (by simpa using hi)) x.2
  have hi : c.val < (bytecodeChunks a.widths).length := by simpa [bytecodeChunks] using hc.1
  have hj : c.val < (bytecodeChunks a.widths ++ ramChunks a.widths).length :=
    hi.trans_le (by simp)
  have heq : (bytecodeChunks a.widths).map Prod.snd = a.widths.bytecode := by
    rw [bytecodeChunks, List.map_map]
    exact List.map_get_finRange _
  rw [Fin.getElem_fin]
  unfold chunkOffset constraintChunks
  rw [List.take_append_of_le_length hj.le, List.take_append_of_le_length hi.le,
    List.getElem_append_left hj, List.getElem_append_left hi]
  exact (prefix_le _ _ hi).trans_eq (congrArg List.sum heq)

/-- The host covers every native round and charges at least its native degree. -/
private lemma native_schedule (i : Fin (hostRounds batch.shape batch.shapes))
    (hi : hostRounds batch.shape batch.shapes - batch.admitted.logKBytecode ≤ i.val) :
    2 ≤ degreeSchedule batch.shape batch.shapes i := by
  have lower (ms : List MemberShape) (n : ℕ) (f : MemberShape → ℕ) :
      n ≤ ms.foldr (fun m acc => max (f m) acc) n := by
    induction ms with
    | nil => exact le_rfl
    | cons m ms ih => exact ih.trans (le_max_right _ _)
  refine le_trans ?_ (lower batch.shapes _ _)
  unfold paddedDegree
  change hostRounds batch.shape batch.shapes - batch.shape.rounds ≤ i.val at hi
  rw [dite_eq_left (show _ ∧ _ from ⟨hi, i.isLt⟩)]
  exact le_rfl

/-- The mirror obligation after the host draws its address coordinates. -/
private def mirrorPost (out : HostOutput batch.shape batch.shapes × O.Data) :=
  BytecodeMirrorsVanishAt batch.admitted (batch.trace out.2) input.native.base.points.r₃
    (tailPoint batch.admitted.logKBytecode out.1.1)

/-- A false mirror polynomial is tested on its own contiguous window of the joint host. -/
private lemma mirror_tree (params : ParameterOutput batch.schedule.geometry) (claims)
    (data : O.Data)
    (h : ¬ BytecodeMirrorsVanish batch.admitted (batch.trace data) input.native.base.points.r₃) :
    Nonempty (RBRSoundnessTree oracleRoles (hostProtocolSpec batch.shape batch.shapes) False
      (fun tr => mirrorPost batch input
        (((hostProtocol (batch.native input coefficients) (batch.members input params) claims).eval
          data tr).2))
      ⟨Choreo.uniformDraw _⟩ (hostRbrError batch.shape batch.shapes)) := by
  unfold BytecodeMirrorsVanish at h
  push Not at h
  obtain ⟨c, hc, hbad⟩ := h
  let n := hostRounds batch.shape batch.shapes
  let w := batch.admitted.logKBytecode
  let off := chunkOffset batch.admitted.widths c
  let digits := (constraintChunks batch.admitted.widths)[c].2
  have hw : w ≤ n := by
    suffices ∀ ms, batch.shape.rounds ≤ hostRounds batch.shape ms from this batch.shapes
    intro ms
    induction ms with
    | nil => exact le_rfl
    | cons m ms ih => exact ih.trans (le_max_right _ _)
  have hd : off + digits ≤ w := chunk_inside batch.admitted c hc
  let idx : Fin digits → Fin n := fun i => ⟨n - w + off + i.val, by omega⟩
  let p := mirrorResidualAtCycle batch.admitted (batch.trace data) c input.native.base.points.r₃
  have hdeg (i : Fin digits) : p.degreeOf i ≤ degreeSchedule batch.shape batch.shapes (idx i) :=
    (bytecode_mirror_degree_le _ _ _ _ i).trans
      (native_schedule batch _ (show n - w ≤ n - w + off + i.val by omega))
  let tree := host_window_tree (batch.native input coefficients) (batch.members input params)
    claims data p idx (offset := n-w+off) (fun _ => rfl) hdeg hbad
  refine ⟨tree.weaken (fun h => h) ?_⟩
  intro tr hacc
  have he := hacc c hc
  rw [host_data, mirror_eval] at he
  have coord (q : Fin n → F128) :
      (fun i : Fin digits => addressCoordinate (admitted := batch.admitted)
        (tailPoint w q) (off + i.val)) = q ∘ idx := by
    funext i
    have hin : off + i.val < batch.admitted.logKBytecode := by change off + i.val < w; omega
    have hout : n - w + (off + i.val) < n := by omega
    simp only [addressCoordinate, dite_eq_left hin, tailPoint, dite_eq_left hout,
      Function.comp_apply, idx, add_assoc]
  rw [coord] at he
  exact he

/-- The host checks both its sums and the mirror obligation. -/
private lemma host_sound (params : ParameterOutput batch.schedule.geometry)
    (hterms : TermsAgree (batch.native input coefficients) (batch.members input params)) :
    (Choreo.oracleVerifier (hostProtocol (batch.native input coefficients)
      (batch.members input params))).rbrSoundnessUsing
      {x | x ∈ hostInputLanguage (batch.native input coefficients) (batch.members input params) ∧
        BytecodeMirrorsVanish batch.admitted (batch.trace x.2) input.native.base.points.r₃}
      {out | out ∈ hostOutputLanguage (batch.native input coefficients)
        (batch.members input params) ∧ mirrorPost batch input out}
      ⟨Choreo.uniformDraw _⟩ (hostRbrError batch.shape batch.shapes) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨claims, data⟩ hfalse => ?_
  by_cases hm : BytecodeMirrorsVanish batch.admitted (batch.trace data) input.native.base.points.r₃
  · have h := host_round_by_round_sound _ _ hterms
    have hd : (claims, data) ∉ hostInputLanguage (batch.native input coefficients)
        (batch.members input params) := fun hc => hfalse ⟨hc, hm⟩
    refine (soundnessTree h hd).weaken (fun hn => hn) ?_
    intro tr ha
    rw [Choreo.oracleVerifier_validAcceptance_iff] at ha ⊢
    exact ⟨ha.1, ha.2.1⟩
  · refine (Classical.choice (mirror_tree batch input coefficients params claims data hm)).weaken
      (fun hn => hn) ?_
    intro tr ha
    rw [Choreo.oracleVerifier_validAcceptance_iff] at ha
    exact ha.2.2

/-- The pack step simply exposes the native opening and both parameter vectors. -/
private lemma pack_sound (params : ParameterOutput batch.schedule.geometry) :
    (Choreo.oracleVerifier (pack batch input coefficients params)).rbrSoundnessUsing
      {out | out ∈ hostOutputLanguage (batch.native input coefficients)
        (batch.members input params) ∧ mirrorPost batch input out}
      batch.outputLanguage ⟨Choreo.uniformDraw _⟩ (fun _ => 0) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨x, data⟩ hfalse =>
    .done fun _ ha => hfalse ?_
  rw [Choreo.oracleVerifier_validAcceptance_iff] at ha
  exact ⟨ha.2.2.2, ha.2.1.2⟩

/-- Once the draws are known, the remaining conditions are exactly the host inputs. -/
private def ready (data : O.Data) (draws : ParameterDraws batch.schedule.geometry) :=
  discrepancy batch input data coefficients = 0 ∧
  batch.recordHolds input.native input.record data ∧
  ((input.ports, draws), data) ∈ batch.schedule.outputLanguage ∧
  BytecodeMirrorsVanish batch.admitted (batch.trace data) input.native.base.points.r₃

/-- Acceptance tests the checks and the returned pair without evaluating the script again. -/
private def Passed {B : Type} (language : Set B) (result : List Choreo.VerifierCheck × B) : Prop :=
  (∀ chk ∈ result.1, chk.holds = true) ∧ result.2 ∈ language

/-- The verifier accepts precisely when every check passes and the output is in the language.
Keep the result pair intact when applying this to a continuation. -/
private lemma acceptance {A B : Type} {p : OracleProtocolSpec}
    (script : Choreo.OracleScript A O B O p) (input : A) (data : O.Data)
    (output : Set (B × O.Data)) (tr : OracleTranscript p) :
    (Choreo.oracleVerifier script).validAcceptance (input, data) tr output ↔
      Passed output ((script input).eval data tr) := by
  rw [Choreo.oracleVerifier_validAcceptance_iff, Prod.eta, Passed]

/-- With no port draw the continuation sees zero parameters and the original data. -/
private lemma empty_phase_eval {B : Type} {p : OracleProtocolSpec} (geometry : PortGeometry)
    (ports : PortInput geometry) (next : Choreo.OracleScript (ParameterOutput geometry) O B O p)
    (data : O.Data) (tr : OracleTranscript p) :
    ((portPhase geometry false ports).bind next).eval data tr =
      (next (ports, 0)).eval data tr := by
  exact Choreo.eval_bind (portPhase (O := O) geometry false ports) next data ⟨⟩ tr

/-- A false condition after the parameter phase is handled by the host. -/
private def continuationTree (s : BytecodeSchedule O) (x : s.batch.Input)
    (γ : Fin s.batch.coefficientCount → F128) (data : O.Data)
    (draws : ParameterDraws s.batch.schedule.geometry) :
    let b := s.batch
    let p := PFunctor.FreeM.append (hostProtocolSpec b.shape b.shapes)
      fun _ => OracleProtocolSpec.done
    RBRSoundnessTree oracleRoles p (ready b x γ data draws) (fun tr =>
      Passed b.outputLanguage ((afterParams b x γ (x.ports, draws)).eval data tr))
      ⟨Choreo.uniformDraw p⟩
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (hostProtocolSpec b.shape b.shapes)
        (fun _ => OracleProtocolSpec.done) (hostRbrError b.shape b.shapes) fun _ _ => 0) := by
  intro b p
  classical
  by_cases h : ready b x γ data draws
  · exact staticTree (fun _ _ => h)
  let params : ParameterOutput b.schedule.geometry := (x.ports, draws)
  let n := b.native x γ
  let ms := b.members x params
  let c := b.claims x γ params
  have hh := host_sound b x γ params (batch_terms s x γ params).1
  have hs := Choreo.rbrSoundnessUsing_bind (hostProtocol n ms) (pack b x γ params)
    hh (pack_sound b x γ params)
  have hf : (c, data) ∉ {q | q ∈ hostInputLanguage n ms ∧
      BytecodeMirrorsVanish b.admitted (b.trace q.2) x.native.base.points.r₃} := by
    rintro ⟨hc, hm⟩
    obtain ⟨he, hr, hp⟩ := (bytecode_parameters_iff s x γ draws data).mp hc
    exact h ⟨sub_eq_zero.mpr he, hr, hp, hm⟩
  unfold p
  rw [Choreo.uniformDraw_append]
  refine (soundnessTree hs hf).weaken (fun _ => not_false) ?_
  exact fun tr => (acceptance (fun claim => (hostProtocol n ms claim).bind (pack b x γ params))
    c data b.outputLanguage tr).mpr

/-- Before port parameters are drawn their identities hold for all parameters. -/
private def beforePorts (data : O.Data) :=
  discrepancy batch input data coefficients = 0 ∧
  batch.recordHolds input.native input.record data ∧
  (input.ports, data) ∈ batch.schedule.inputLanguage ∧
  BytecodeMirrorsVanish batch.admitted (batch.trace data) input.native.base.points.r₃

/-- The host uses the port parameters for its own upstream claims. A false port
identity is charged at the parameter draw, and any other false claim persists because
the draw changes neither the upstream claims nor the oracle tables. -/
private lemma phase_sound :
    (Choreo.oracleVerifier (portPhase (O := O) batch.schedule.geometry true)).rbrSoundnessUsing
      {z | z.1 = input.ports → beforePorts batch input coefficients z.2}
      {z | z.1.1 = input.ports → ready batch input coefficients z.2 z.1.2}
      ⟨Choreo.uniformDraw _⟩ (portPhaseError batch.schedule.geometry true) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨ports, data⟩ hbad => ?_
  have same : ports = input.ports := by
    by_contra h
    exact hbad (fun he => (h he).elim)
  subst ports
  have preserve := (phase_preserves (O := O) batch.schedule.geometry true input.ports data).1
  by_cases hp : (input.ports, data) ∈ batch.schedule.inputLanguage
  · refine staticTree fun tr hacc => ?_
    rw [Choreo.oracleVerifier_validAcceptance_iff] at hacc
    have hr := hacc.2 (preserve tr).1
    rw [(preserve tr).2] at hr
    exact hbad fun _ => ⟨hr.1, hr.2.1, hp, hr.2.2.2⟩
  · have hs := parameter_round_by_round_sound (O := O)
      batch.schedule.geometry batch.schedule.reads batch.schedule.tables
    refine (soundnessTree hs hp).weaken (fun hn => hn) ?_
    intro tr hacc
    erw [Choreo.oracleVerifier_validAcceptance_iff] at hacc ⊢
    refine ⟨hacc.1, ?_⟩
    have hr := hacc.2 (preserve tr).1
    change (((portPhase (O := O) batch.schedule.geometry true input.ports).eval data tr).2.1,
      _) ∈ batch.schedule.outputLanguage
    rw [show ((portPhase (O := O) batch.schedule.geometry true input.ports).eval data tr).2.1 =
      (input.ports, _) from Prod.ext (preserve tr).1 rfl]
    exact hr.2.2.1

/-- One challenge when a port is occupied, and no challenge when the schedule is empty. -/
private def phaseTree (s : BytecodeSchedule O) (x : s.batch.Input)
    (γ : Fin s.batch.coefficientCount → F128) (data : O.Data)
    (occupied : Bool) (ho : s.batch.schedule.occupied = occupied) :
    let b := s.batch
    let p := PFunctor.FreeM.append (hostProtocolSpec b.shape b.shapes)
      fun _ => OracleProtocolSpec.done
    let q := portPhaseSpec b.schedule.geometry occupied
    RBRSoundnessTree oracleRoles (PFunctor.FreeM.append q fun _ => p)
      (beforePorts b x γ data)
      (fun tr =>
        Passed b.outputLanguage (((portPhase b.schedule.geometry occupied x.ports).bind
          (afterParams b x γ)).eval data tr))
      ⟨Choreo.uniformDraw _⟩
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles q (fun _ => p)
        (portPhaseError b.schedule.geometry occupied) fun _ =>
        combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (hostProtocolSpec b.shape b.shapes)
          (fun _ => OracleProtocolSpec.done) (hostRbrError b.shape b.shapes) fun _ _ => 0) := by
  intro b p q
  cases occupied
  · have hempty : occupiedFamilies b.schedule.geometry = [] := by
      simpa [PortSchedule.occupied, b] using ho
    refine (continuationTree s x γ data 0).weaken ?_ ?_
    · intro hfalse hready
      refine hfalse ⟨hready.1, hready.2.1, ?_, hready.2.2.2⟩
      intro draws claim hmem
      simp [portMemberClaims, hempty] at hmem
    · intro tr hacc
      rw [empty_phase_eval b.schedule.geometry x.ports (afterParams b x γ) data tr] at hacc
      exact hacc
  · classical
    by_cases good : beforePorts b x γ data
    · exact staticTree fun _ _ => good
    have host : (Choreo.oracleVerifier (afterParams b x γ)).rbrSoundnessUsing
        {z | z.1.1 = x.ports → ready b x γ z.2 z.1.2}
        b.outputLanguage ⟨Choreo.uniformDraw p⟩
        (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (hostProtocolSpec b.shape b.shapes)
          (fun _ => OracleProtocolSpec.done) (hostRbrError b.shape b.shapes) fun _ _ => 0) := by
      refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨⟨ports, draws⟩, tables⟩ h => ?_
      have same : ports = x.ports := by
        by_contra hn
        exact h (fun he => (hn he).elim)
      subst ports
      refine (continuationTree s x γ tables draws).weaken (fun _ hr => h fun _ => hr) ?_
      exact fun tr => (acceptance (afterParams b x γ) (x.ports, draws) tables
        b.outputLanguage tr).mp
    have hs := Choreo.rbrSoundnessUsing_bind (portPhase (O := O) b.schedule.geometry true)
      (afterParams b x γ) (phase_sound b x γ) host
    have hf : (x.ports, data) ∉ {z | z.1 = x.ports → beforePorts b x γ z.2} :=
      fun h => good (h rfl)
    rw [Choreo.uniformDraw_append]
    refine (soundnessTree hs hf).weaken (fun _ => not_false) ?_
    exact fun tr => (acceptance (fun ports =>
      (portPhase (O := O) b.schedule.geometry true ports).bind (afterParams b x γ))
      x.ports data b.outputLanguage tr).mpr

/-- Only the native discrepancy can become true at the coefficient draw. -/
private lemma coefficient_bound (data : O.Data)
    (h : (input, data) ∉ batch.inputLanguage)
    (hh : configuredHaltCheck batch.admitted batch.bytecode = true) :
    Pr{let γ ← $ᵗ (Fin batch.coefficientCount → F128)}[beforePorts batch input γ data] ≤
      (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  by_cases hn : ConfiguredReadAddressIdentity batch.admitted batch.bytecode batch.occupancy
      input.native (batch.trace data)
  · refine (prEvent_mono _ _ (fun _ => False) ?_).trans (by simp)
    exact fun _ hg => h ⟨⟨hh, hn, hg.2.2.2⟩, hg.2.1, hg.2.2.1⟩
  exact (prEvent_mono _ _ _ fun _ hg => hg.1).trans (discrepancy_bound batch input data hn)

/-- Removing a leading verifier check preserves every later check and the output. -/
private lemma drop_check {B : Type} (first : Choreo.VerifierCheck)
    (rest : List Choreo.VerifierCheck × B) (language : Set B)
    (accepted : Passed language (first :: rest.1, rest.2)) :
    Passed language rest :=
  ⟨fun chk hm => accepted.1 chk (List.mem_cons_of_mem _ hm), accepted.2⟩

/-- The two early draws and the host each pay their own error in the joint batch. -/
theorem bytecode_host_round_by_round_sound : BytecodeHostRoundByRoundSound := by
  intro O s b
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨x, data⟩ hfalse => ?_
  by_cases hh : configuredHaltCheck b.admitted b.bytecode = true
  · refine .oracleChallenge (C := Fin b.coefficientCount → F128) (rest := b.afterCoefficientsSpec)
      (fun γ => beforePorts b x γ data) (fun _ => coefficient_bound b x data hfalse hh)
      fun γ => ?_
    refine (phaseTree s x γ data _ rfl).weaken (fun hn => hn) ?_
    intro tr hacc
    have passed := (acceptance b.run x data b.outputLanguage ⟨γ, tr⟩).mp hacc
    exact drop_check ⟨"final row halts", decide (configuredHaltCheck b.admitted b.bytecode = true)⟩
      (((portPhase (O := O) b.schedule.geometry b.schedule.occupied x.ports).bind
        (afterParams b x γ)).eval data tr) b.outputLanguage passed
  · refine staticTree fun tr hacc => hh ?_
    rw [Choreo.oracleVerifier_validAcceptance_iff] at hacc
    exact of_decide_eq_true (hacc.1 _ List.mem_cons_self)

/-- The auxiliary witness is empty, so round-by-round soundness gives knowledge soundness. -/
theorem bytecode_host_knowledge_sound : BytecodeHostKnowledgeSound :=
  fun schedule => Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (bytecode_host_round_by_round_sound schedule)

end BinaryJoltQed.Piop.Integer.Bridge.HostProofs
