import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Replay
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Certificate
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.MirrorWindow
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.SoundnessTree
import BinaryJoltQed.Piop.Router.Cycles.Proofs.Configured

/-!
# Carrying the pointer and parity identities through the cycle challenges

The cycle batch tests the pointer and parity identities at its own challenges. A failed identity
gives a nonzero polynomial on those challenges.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge.CycleProofs

open Interactive Interaction PFunctor Sumcheck MvPolynomial Verifier.Transcript
open Router.Cycles HostProofs
open scoped ENNReal

variable {O : OracleBundle} {a : Verifier.Admitted} {S : Type}

/-- Read the quintic rounds' challenges in coordinate order. -/
private def point : (n : ℕ) → OracleTranscript (quinticCodec.sumcheckProtocolSpec n) →
    Fin n → F128
  | 0, _ => Fin.elim0
  | n + 1, ⟨_, r, rest⟩ => Fin.cons r (point n rest)

/-- Decoding compressed messages leaves the challenges unchanged. -/
private lemma decoded (n : ℕ) (t : F128) (tr : OracleTranscript (quinticCodec.sumcheckProtocolSpec n)) :
    sumcheckChallenges F128 5 n (quinticCodec.decodeTranscript ![0,1] n t tr) = point n tr := by
  induction n generalizing t with
  | zero => rfl
  | succ n ih =>
    rcases tr with ⟨msg, r, rest⟩
    rw [Codec.decodeTranscript, sumcheckChallenges, point, ih]

/-- A decoded Sum-check fixes every member's variables at the common point. -/
private lemma fixed (m : Summand F128 5) (n : ℕ) (t : F128) (s : m.Stmt n)
    (data : (m.Oracle n).Data) (tr : OracleTranscript (quinticCodec.sumcheckProtocolSpec n)) :
    ∃ cs last, (m.sumcheckWith ![0,1] quinticCodec n Unit (t,s)).eval data tr =
      (cs, (last, m.fixStmts (point n tr) s), (m.fixOracles (point n tr)).f data) := by
  rw [Summand.eval_sumcheckWith]
  refine ⟨_, _, Prod.ext rfl (Prod.ext (Prod.ext rfl ?_) ?_)⟩
  · rw [Summand.eval_sumcheck_stmt, decoded]
  · rw [Summand.eval_sumcheck_data, decoded]

/-- The core outputs the actual round point and unchanged data even on a failing path. -/
private lemma core_result (batch : MemberBatch a O S) (lead : Fin batch.count)
    (stmt : S) (data : O.Data) (w : Fin batch.count → F128)
    (tr : OracleTranscript (quinticCodec.sumcheckProtocolSpec a.logT)) (opening : batch.Opening) :
    ((configuredCore a batch lead stmt).eval data
      (Generic.Transcript.append (Batching.combineClaimsProtocolSpec (Fin batch.count → F128))
      (fun _ => FreeM.append (quinticCodec.sumcheckProtocolSpec a.logT) fun _ =>
        OracleProtocolSpec.message batch.Opening fun _ => OracleProtocolSpec.done)
      ⟨w, ⟨⟩⟩ (Generic.Transcript.append
      (quinticCodec.sumcheckProtocolSpec a.logT)
      (fun _ => OracleProtocolSpec.message batch.Opening fun _ => OracleProtocolSpec.done)
      tr ⟨opening, ⟨⟩⟩))).2 = (batch.output stmt (point _ tr) opening, data) := by
  let members := fun i => (batch.member stmt i).toSummand
  let start := FixedCycleCoordinates.initial a
  obtain ⟨cs, last, h⟩ := fixed (Summand.sumOf members) a.logT (w ⬝ᵥ batch.claim stmt)
    (w, fun _ => start) (fun _ => data) tr
  erw [Summand.sumOf_fixStmts members (point _ tr) w (fun _ => start), Summand.fixOracles_sumOf] at h
  have hp : FixedCycleCoordinates.toPoint ((members lead).fixStmts (point _ tr) start) = point _ tr := by
    funext i
    unfold FixedCycleCoordinates.toPoint
    dsimp only [members]
    simp only [(ReplayProofs.cycle_fix (batch.member stmt lead) (point _ tr) start data).1]
    simp [start, FixedCycleCoordinates.initial]
  unfold configuredCore
  erw [Choreo.eval_bind, Batching.eval_combineClaims]
  dsimp only [CoreDefinitions.independentGenerator]
  erw [Choreo.eval_bind, Choreo.eval_mapBundle, h]
  dsimp only
  erw [hp]
  exact Prod.ext rfl (ReplayProofs.cycle_fix (batch.member stmt lead) (point _ tr) start data).2

/-- Each challenge can make an invalid interpolation condition true at at most five values. -/
private lemma rounds (Opening : Type) (n : ℕ) (g : (Fin n → F128) → F128)
    (accepts : OracleTranscript (FreeM.append (quinticCodec.sumcheckProtocolSpec n)
      fun _ => OracleProtocolSpec.message Opening fun _ => OracleProtocolSpec.done) → Prop)
    (h : ∀ tr tail, accepts (Generic.Transcript.append (quinticCodec.sumcheckProtocolSpec n)
        (fun _ => OracleProtocolSpec.message Opening fun _ => OracleProtocolSpec.done) tr tail) →
      g (point n tr) = 0) :
    Nonempty (RBRSoundnessTree oracleRoles
      (FreeM.append (quinticCodec.sumcheckProtocolSpec n)
        fun _ => OracleProtocolSpec.message Opening fun _ => OracleProtocolSpec.done)
      (certifies (fun _ => 5) n g) accepts ⟨Choreo.uniformDraw _⟩
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (quinticCodec.sumcheckProtocolSpec n)
        (fun _ => OracleProtocolSpec.message Opening fun _ => OracleProtocolSpec.done)
        (quinticCodec.sumcheckRbrError n) fun _ _ => 0)) := by
  induction n with
  | zero =>
    refine ⟨.messageKeep fun v => .done fun hfalse hacc => hfalse ?_⟩
    exact ⟨.leaf, trivial, h ⟨⟩ ⟨v, ⟨⟩⟩ hacc⟩
  | succ n ih =>
    refine ⟨.messageKeep fun msg => ?_⟩
    refine .oracleChallenge (C := F128) (rest := FreeM.append
      (quinticCodec.sumcheckProtocolSpec n) fun _ =>
        OracleProtocolSpec.message Opening fun _ => OracleProtocolSpec.done)
      (fun ch => certifies (fun _ => 5) n (fun y => g (Fin.cons ch y))) ?_ fun ch => ?_
    · exact certify_bound (fun _ => 5) n g
    exact Classical.choice (ih (fun y => g (Fin.cons ch y)) (fun tr => accepts ⟨msg, ch, tr⟩)
      fun tr tail => h ⟨msg, ch, tr⟩ tail)

variable {oracles : ConfiguredOracles a} {phase : Option LinkPhase}

/-- A nonzero polynomial cannot vanish on a nested interpolation grid of the router's arity. -/
private lemma no_grid {n : ℕ} (p : MvPolynomial (Fin n) F128)
    (hd : ∀ i, p.degreeOf i ≤ 5) (hp : p ≠ 0) :
    ¬ certifies (fun _ => 5) n (fun x => eval x p) := by
  rintro ⟨tree, ht, hv⟩
  exact hp (NestedEvaluationTree.eq_zero_of_vanishes_comp (fun i => Nat.succ_pos _) tree p
    id (m := 0) (fun i => (zero_add i.val).symm)
    (fun i => Nat.lt_succ_of_le (hd i)) ht hv)

/-- The cycle core samples the evaluation point, regardless of the claimed openings. -/
private def core_tree (native : NativeConfiguration a oracles S phase)
    (stmt : LinkedStatement S phase) (data : oracles.bundle.Data)
    (contract : native.OutputContract) (p : MvPolynomial (Fin a.logT) F128)
    (hd : ∀ i, p.degreeOf i ≤ 5) (hp : p ≠ 0) :
    let batch := native.batch.withHosted a none
    let lead := native.batch.firstRouter a none
    RBRSoundnessTree oracleRoles (configuredCoreSpec a.logT batch.count batch.Opening) False
      (fun tr => let result := ((configuredCore a batch lead stmt).eval data tr).2
                 result.2 = data → eval (native.batch.outputCyclePoint result.1) p = 0)
      ⟨@Choreo.uniformDraw _ (configuredUniformChallenges a.logT none batch.count batch.Opening)⟩
      (configuredCoreRoundError a.logT batch.count batch.Opening) := by
  intro batch lead
  refine .oracleChallenge (fun _ => False) (by intro; simp) fun w => ?_
  refine RBRSoundnessTree.weaken (curState := certifies (fun _ => 5) a.logT (fun x => eval x p))
    (fun _ => no_grid p hd hp) (fun _ h => h) ?_
  refine Classical.choice (rounds batch.Opening a.logT (fun x => eval x p) _ ?_)
  rintro tr ⟨opening, ⟨⟩⟩ h
  have e := core_result batch lead stmt data w tr opening
  exact (congrArg (fun x => eval x p) (contract stmt (point _ tr) opening).2.1.symm).trans
    ((congrArg (fun z => eval (native.batch.outputCyclePoint z) p) (congrArg Prod.fst e).symm).trans
      (h (congrArg Prod.snd e)))

/-- After the link message the continuation reads the linked statement on the
original oracles. The link itself contributes no checks. -/
private lemma link_eval {link : LinkPhase} {result : Type} {spec : OracleProtocolSpec}
    (native : NativeConfiguration a oracles S (some link)) (stmt : S)
    (next : Choreo.OracleScript (LinkedStatement S (some link)) oracles.bundle result
      oracles.bundle spec) (data : oracles.bundle.Data) (draws : Fin link.draws → F128)
    (claims : link.Targets) (tr : OracleTranscript spec) :
    (((linkPhase a link native stmt).bind next).eval data ⟨draws, claims, tr⟩).2 =
      ((next ⟨stmt, draws, claims⟩).eval data tr).2 :=
  congrArg Prod.snd (Choreo.eval_bind (linkPhase a link native stmt) next data
    ⟨draws, claims, ⟨⟩⟩ tr)

/-- A link challenge and its prover message precede the same cycle core. -/
private def configured_tree (native : NativeConfiguration a oracles S phase)
    (stmt : S) (data : oracles.bundle.Data) (linkError : ℝ≥0∞)
    (contract : native.OutputContract) (p : MvPolynomial (Fin a.logT) F128)
    (hd : ∀ i, p.degreeOf i ≤ 5) (hp : p ≠ 0) :
    let batch := native.batch.withHosted a none
    RBRSoundnessTree oracleRoles (configuredProtocolSpec a.logT phase batch.count batch.Opening)
      False (fun tr => let result := ((configuredProtocol a phase native none stmt).eval data tr).2
                       result.2 = data → eval (native.batch.outputCyclePoint result.1) p = 0)
      ⟨Choreo.uniformDraw (configuredProtocolSpec a.logT phase batch.count batch.Opening)⟩
      (configuredRoundError a.logT linkError phase batch.count batch.Opening) := by
  cases phase with
  | none => exact core_tree native stmt data contract p hd hp
  | some phase =>
    refine .oracleChallenge (fun _ => False) (by intro; simp) fun w => .messageKeep fun z => ?_
    refine (core_tree native ⟨stmt, w, z⟩ data contract p hd hp).weaken (fun h => h) ?_
    intro tr h
    dsimp only [configuredProtocol] at h
    erw [link_eval native stmt _ data w z tr] at h
    exact h

/-- A failed pointer or parity identity gives a nonzero polynomial that the output must kill. -/
private lemma witness (host : CycleHost O) (c : PointerCertificateView host.view)
    (data : O.Data)
    (h : ¬ (host.view.pointer.OneHot host.view.live data ∧ ParityCoverage host.view data)) :
    ∃ p : MvPolynomial (Fin host.view.logT) F128, (∀ i, p.degreeOf i ≤ 5) ∧ p ≠ 0 ∧
      ∀ out, host.residualsAt c out data → eval (host.cyclePoint out) p = 0 := by
  by_cases hot : host.view.pointer.OneHot host.view.live data
  · have bad : ¬ ParityCoverage host.view data := fun he => h ⟨hot, he⟩
    let p := tableExtension (liveCountTable host.view data) +
      tableExtension (host.view.otherCountTable data) - tableExtension (host.view.adviceTable data)
    refine ⟨p, fun i => ?_, ?_, fun out ho => ?_⟩
    · refine (degreeOf_sub_le i _ _).trans (max_le ?_ ((degreeOf_tableExtension _ _).trans
        (by decide)))
      exact (degreeOf_add_le i _ _).trans ((max_le (degreeOf_tableExtension _ _)
        (degreeOf_tableExtension _ _)).trans (by decide))
    · intro hz
      apply bad
      intro i
      have he := congrArg (eval (bitVertex i)) hz
      simpa only [p, map_sub, map_add, map_zero, eval_tableExtension_vertex, sub_eq_zero] using he
    · simpa only [p, map_sub, map_add, eval_tableExtension, sub_eq_zero] using ho.2
  · rw [← (CertificateProofs.pointer_identities_iff host.view c data).1] at hot
    unfold PointerCertified at hot
    push Not at hot
    obtain ⟨x, m, r, hbad⟩ := hot
    obtain ⟨p, hd, he⟩ :=
      ((CertificateProofs.pointer_residual_degrees host.view c data).2 r).1 m
    refine ⟨p, fun i => (hd i).trans (by decide), ?_, fun out ho => (he _).trans (ho.1 m r)⟩
    intro hz
    exact hbad ((he x).symm.trans (by rw [hz, map_zero]))

/-- Use the native soundness tree for false router or carried claims. For a false bridge
identity use its interpolation tree on the very same challenges. -/
theorem cycle_host_carries_pointers : CycleHostCarriesPointers := by
  intro O host c linkError carried contract terms links _hfamily
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨stmt, data⟩ hx => ?_
  by_cases h : (stmt, data) ∈ configuredInputLanguage host.phase host.configured none ∧
      carried (host.native.view stmt).slotPoint data
  · apply Classical.choice
    obtain ⟨p, hd, hp, kill⟩ := witness host c data (fun he => hx ⟨h.1, h.2, he⟩)
    constructor
    refine (configured_tree host.configured stmt data linkError contract p hd hp).weaken
      (fun h => h) ?_
    intro tr ha
    rw [Choreo.oracleVerifier_validAcceptance_iff] at ha
    intro result same
    refine kill result.1.1 ?_
    rw [← same]
    exact ha.2.2.2
  · let empty : Empty → (Fin 17 → F128) → O.Data → Fin (2 ^ host.view.logT) → F128 :=
      Empty.elim
    have hs := configured_carries_deferred_claims host.view.admitted (cycleOracles host.view)
      host.Statement host.phase host.configured none linkError empty carried terms contract links
    have bad : (stmt, data) ∉ configuredCarriedInputLanguage host.phase host.configured none
        empty carried := fun hi => h ⟨hi.1, hi.2.1⟩
    refine (soundnessTree hs bad).weaken (fun hh => hh) ?_
    intro tr ha
    rw [Choreo.oracleVerifier_validAcceptance_iff] at ha ⊢
    exact ⟨ha.1, ha.2.1, ha.2.2.1, fun i => i.elim⟩

end BinaryJoltQed.Piop.Integer.Bridge.CycleProofs
