import BinaryJoltQed.Piop.Router.Slots.Proofs.Certificates
import ArkLib.Interactive.Security.Composition.RoundByRoundSoundness

/-!
# Soundness at a fixed input

The prefix and continuation depend on earlier draws. A certificate at a fixed input lets
each continuation use those draws, while keeping the verifier's checks in the leaf predicate.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Slots

open Interactive Interaction OracleComp PFunctor FreeM Sumcheck Interaction.TwoParty.Lens
open BinaryJoltQed.Verifier.Transcript
open scoped ENNReal NNReal

namespace Checked

/-- A bounded state function gives a tree rooted at its empty-transcript state. -/
private def treeOf {A : Type} (a : A) :
    {p : OracleProtocolSpec} → {L : Set A} → {accept : A → OracleTranscript p → Prop} →
    {draw : QueryImpl (challengeSpec oracleRoles p) ProbComp} → {err : Errors p} →
    (F : StateFunction oracleRoles p A L accept) → F.BoundedAt draw err a →
    RBRSoundnessTree oracleRoles p (F.toFun (.root _) () a) (accept a) draw err
  | .pure _, _, _, _, _, F, _ => .done (F.fullTranscript (.root _) () a)
  | .liftBind pos next, _, _, draw, _, F, bound => by
    let step := fun x => (F.child x).toFun (.root _) () a
    cases h : owner oracleRoles pos with
    | sender =>
      exact .proverMove h step (F.proverMove (.root _) () a h)
        fun x => treeOf a (F.child x) (bound.child x)
    | receiver =>
      refine .challenge h step (fun hn => ?_) fun x => treeOf a (F.child x) (bound.child x)
      have cost := bound pos next (.root _) h ()
      have sample : sampleAt oracleRoles draw (.root _) h = rootDraw oracleRoles pos next draw h :=
        LawfulFunctor.id_map _
      rw [sample] at cost
      exact (prEvent_mono _ _ _ fun _ hx => ⟨hn, hx⟩).trans cost

/-- Graft a certificate for the continuation onto each leaf of a certificate. -/
private def graft {q : OracleProtocolSpec} (dq : Choreo.Draw q) (eq : Errors q) :
    {p : OracleProtocolSpec} → {state : Prop} → {accept : OracleTranscript p → Prop} →
    {draw : QueryImpl (challengeSpec oracleRoles p) ProbComp} → {err : Errors p} →
    RBRSoundnessTree oracleRoles p state accept draw err →
    (result : OracleTranscript (FreeM.append p fun _ => q) → Prop) →
    (∀ tr, RBRSoundnessTree oracleRoles q (accept tr)
      (fun tail => result (Generic.Transcript.append p (fun _ => q) tr tail)) ⟨dq⟩ eq) →
    RBRSoundnessTree oracleRoles (FreeM.append p fun _ => q) state result
      ⟨combineDraw oracleRoles p (fun _ => q) draw fun _ => dq⟩
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p (fun _ => q) err fun _ => eq)
  | _, _, _, _, _, .done closing, _, next =>
      (next ⟨⟩).weaken closing (fun _ h => h)
  | _, _, _, _, _, .proverMove hs fresh step sub, result, next =>
      .proverMove hs fresh step fun x =>
        graft dq eq (sub x) (fun tr => result ⟨x, tr⟩) (fun tr => next ⟨x, tr⟩)
  | _, _, _, _, _, .challenge hr fresh bound sub, result, next =>
      .challenge hr fresh bound fun x =>
        graft dq eq (sub x) (fun tr => result ⟨x, tr⟩) (fun tr => next ⟨x, tr⟩)

/-- A failed check rules out every continuation, independently of future draws. -/
private def rejected : {p : OracleProtocolSpec} → {state : Prop} →
    {accept : OracleTranscript p → Prop} →
    {draw : QueryImpl (challengeSpec oracleRoles p) ProbComp} → {err : Errors p} →
    (∀ tr, ¬ accept tr) → RBRSoundnessTree oracleRoles p state accept draw err
  | .pure _, _, _, _, _, h => .done fun _ => h _
  | .liftBind (.message _) _, _, _, _, _, h => .messageKeep fun x => rejected fun tr => h ⟨x, tr⟩
  | .liftBind (.oracle _ _) _, _, _, _, _, h =>
    .proverMove rfl (fun _ => False) (fun _ _ => id) fun x => rejected fun tr => h ⟨x, tr⟩
  | .liftBind (.challenge _) _, _, _, _, _, h =>
    .challenge rfl (fun _ => False) (by intro; simp) fun x => rejected fun tr => h ⟨x, tr⟩

end Checked

variable {O M N : OracleBundle} {A B : Type} {p q : OracleProtocolSpec}
    [Choreo.HasUniformChallenges p] [Choreo.HasUniformChallenges q]

/-- A soundness tree whose leaves require both successful checks and a true output. -/
def Checked (s : Choreo .oracle (.base O) M Unit Unit A p) (d : O.Data)
    (state : Prop) (post : A → M.Data → Prop) (err : Errors p) : Prop :=
  Nonempty (RBRSoundnessTree oracleRoles p state
    (fun tr => (∀ chk ∈ (s.eval d tr).1, chk.holds = true) ∧
      post (s.eval d tr).2.1 (s.eval d tr).2.2) ⟨Choreo.uniformDraw p⟩ err)

/-- Use a sound script at one input and translate its precondition and output on that run. -/
theorem Checked.of_sound {s : Choreo.OracleScript A O B M p Unit Unit}
    {L : Set (A × O.Data)} {R : Set (B × M.Data)} {err : Errors p}
    (sound : (Choreo.oracleVerifier s).rbrSoundnessUsing L R ⟨Choreo.uniformDraw p⟩ err)
    {a : A} {d : O.Data} {state : Prop} {post : B → M.Data → Prop}
    (start : (a, d) ∈ L → state)
    (finish : ∀ tr, post ((s a).eval d tr).2.1 ((s a).eval d tr).2.2 →
      ((s a).eval d tr).2 ∈ R) :
    Checked (s a) d state post err := by
  rw [OracleVerifier.rbrSoundnessUsing_iff] at sound
  obtain ⟨F, bound⟩ := sound
  have tree := treeOf (a, d) F.extendToLanguage
    (StateFunction.BoundedAt.extendToLanguage bound (a, d))
  refine ⟨tree.weaken (fun hn h => hn (start (F.extendToLanguage.emptyTranscript _ h))) ?_⟩
  exact fun tr h => (Choreo.oracleVerifier_validAcceptance_iff s a d tr R).mpr
    ⟨h.1, finish tr h.2⟩

/-- Compose certificates, retaining the checks from both scripts. -/
theorem Checked.bind {s : Choreo .oracle (.base O) M Unit Unit A p}
    {k : A → Choreo .oracle (.base M) N Unit Unit B q} {d : O.Data} {state : Prop}
    {mid : A → M.Data → Prop} {post : B → N.Data → Prop} {err : Errors p} {cost : Errors q}
    (hs : Checked s d state mid err)
    (hk : ∀ a data, Checked (k a) data (mid a data) post cost) :
    Checked (s.bind k) d state post
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p (fun _ => q) err fun _ => cost) := by
  classical
  unfold Checked
  rw [Choreo.uniformDraw_append]
  obtain ⟨tree⟩ := hs
  refine ⟨graft (Choreo.uniformDraw q) cost tree _ (fun tr => ?_)⟩
  by_cases ok : ∀ chk ∈ (s.eval d tr).1, chk.holds = true
  · refine (Classical.choice (hk (s.eval d tr).2.1 (s.eval d tr).2.2)).weaken
      (fun hn h => hn ⟨ok, h⟩) ?_
    intro tail h
    rw [Choreo.eval_bind] at h
    exact ⟨fun chk hc => h.1 chk (List.mem_append_right _ hc), h.2⟩
  · refine rejected fun tail h => ok ?_
    rw [Choreo.eval_bind] at h
    exact fun chk hc => h.1 chk (List.mem_append_left _ hc)

/-- An impossible output needs no challenge error. -/
theorem Checked.impossible {s : Choreo .oracle (.base O) M Unit Unit A p} {d : O.Data}
    {state : Prop} {post : A → M.Data → Prop} {err : Errors p}
    (h : ∀ tr, ¬ post (s.eval d tr).2.1 (s.eval d tr).2.2) :
    Checked s d state post err :=
  ⟨rejected fun tr ha => h tr ha.2⟩

/-- Certificates at each input give round-by-round soundness of the verifier. -/
theorem Checked.sound {s : Choreo.OracleScript A O B M p Unit Unit}
    {L : Set (A × O.Data)} {R : Set (B × M.Data)} {err : Errors p}
    (cert : ∀ a d, Checked (s a) d ((a, d) ∈ L) (fun b data => (b, data) ∈ R) err) :
    (Choreo.oracleVerifier s).rbrSoundnessUsing L R ⟨Choreo.uniformDraw p⟩ err := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨a, d⟩ hn => ?_
  exact (Classical.choice (cert a d)).weaken (fun _ => hn)
    fun tr h => (Choreo.oracleVerifier_validAcceptance_iff s a d tr R).mp h

/-- Strengthen the output test or weaken the initial test of a certificate. -/
theorem Checked.weaken {s : Choreo .oracle (.base O) M Unit Unit A p} {d : O.Data}
    {state prior : Prop} {post result : A → M.Data → Prop} {err : Errors p}
    (cert : Checked s d state post err)
    (start : state → prior) (finish : ∀ a data, result a data → post a data) :
    Checked s d prior result err := by
  obtain ⟨tree⟩ := cert
  exact ⟨tree.weaken (mt start) fun _ h => ⟨h.1, finish _ _ h.2⟩⟩

/-- Inline challenges use the bound at the root and the certificate for the sampled branch. -/
theorem Checked.draw {C : Type} [SampleableType C]
    {k : C → Choreo .oracle (.base O) M Unit Unit A p} {d : O.Data}
    {state : Prop} {post : A → M.Data → Prop} {err : Errors (OracleProtocolSpec.challenge C p)}
    (next : C → Prop)
    (bound : ¬ state → Pr{let c ← $ᵗ C}[next c] ≤ err ⟨.inl ⟨⟩, rfl⟩)
    (branches : ∀ c, Checked (k c) d (next c) post (errChild oracleRoles err c)) :
    Checked (.challenge C k) d state post err :=
  ⟨.oracleChallenge next bound fun c => Classical.choice (branches c)⟩

/-- Sending a message cannot repair a false state. -/
theorem Checked.message {X : Type} {k : X → Choreo .oracle (.base O) M Unit Unit A p}
    {msg : Unit → O.Data → ProbComp ((_ : X) × Unit)}
    {d : O.Data} {state : Prop} {post : A → M.Data → Prop}
    {err : Errors (OracleProtocolSpec.message X fun _ => p)}
    (branches : ∀ x, Checked (k x) d state post (errChild oracleRoles err x)) :
    Checked (.send X msg k) d state post err :=
  ⟨.messageKeep fun x => Classical.choice (branches x)⟩

/-- A full-degree schedule permits ArkLib's soundness bound at every round. -/
private theorem scheduled_sound {b : ℕ} (S : Summand F128 b) (n : ℕ) (ds : Fin n → ℕ)
    (full : ∀ i, ds i = b) :
    (Choreo.oracleVerifier (Hosted.scheduledSumcheck S (Hosted.degreeLeftOf ds) n Unit)).rbrSoundnessUsing
      (S.language ![0, 1] n) (S.language ![0, 1] 0)
      ⟨Choreo.uniformDraw (Hosted.scheduledSumcheckProtocolSpec b (Hosted.degreeLeftOf ds) n)⟩
      (Hosted.scheduledRbrError b (Hosted.degreeLeftOf ds) n) := by
  let codec k := Hosted.scheduledCodec b (Hosted.degreeLeftOf ds k)
  refine Choreo.rbrSoundness_repeatDown (T := fun k => F128 × S.Stmt k) (B := S.Oracle)
    (W := fun _ => Unit) (p := fun k => (codec k).roundProtocolSpec) n
    (fun k => S.roundWith ![0, 1] (codec k) k) (S.sumcheckWith ![0, 1] (Hosted.scheduledCodec b 0) 0)
    (S.language ![0, 1]) (fun k _ =>
      (((Hosted.degreeLeftOf ds k : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞))
    ?_ (S.sumcheck_zero_rbrSoundness ![0, 1])
  intro k
  have eq : Hosted.degreeLeftOf ds k = b := by
    rw [Hosted.degreeLeftOf, dite_eq_left k.isLt, full]
  simpa only [eq] using S.roundWith_rbrSoundness ![0, 1] (codec k) k

/-- On any transcript, the scheduled loop fixes its statement at the draws in order. -/
private theorem scheduled_fixes {b : ℕ} (S : Summand F128 b) (degree : ℕ → ℕ) (n : ℕ)
    (input : F128 × S.Stmt n) (d : (S.Oracle n).Data)
    (tr : OracleTranscript (Hosted.scheduledSumcheckProtocolSpec b degree n)) :
    let out := (Hosted.scheduledSumcheck S degree n Unit input).eval d tr
    ∃ r : Fin n → F128, out.2.1.2 = S.fixStmts r input.2 ∧ out.2.2 = (S.fixOracles r).f d := by
  induction n with
  | zero => exact ⟨Fin.elim0, rfl, rfl⟩
  | succ n ih =>
    let spec := (Hosted.scheduledCodec b (degree n)).roundProtocolSpec
    let rest := fun _ : Path spec => Hosted.scheduledSumcheckProtocolSpec b degree n
    obtain ⟨⟨msg, r, ⟨⟩⟩, tail, rfl⟩ : ∃ first tail,
        tr = Generic.Transcript.append spec rest first tail :=
      ⟨_, _, (Generic.Transcript.append_split spec rest tr).symm⟩
    dsimp only [Hosted.scheduledSumcheck]
    erw [Choreo.repeatDown_succ, Choreo.eval_bind]
    let mid := (S.roundWith ![0, 1] (Hosted.scheduledCodec b (degree n)) n Unit input).eval
      d ⟨msg, r, ⟨⟩⟩
    obtain ⟨xs, stmt, data⟩ := ih mid.2.1 mid.2.2 tail
    refine ⟨Fin.cons r xs, ?_⟩
    rw [Summand.fixStmts, Summand.fixOracles, Fin.cons_zero, Fin.tail_cons]
    exact ⟨stmt, data⟩

/-- The symbolic loop preserves the oracles and records all draws in its list. -/
private theorem symbolic_fixes (b n : ℕ) (x : (O.Data → Sumcheck.Input F128 b n) × List F128)
    (r : Fin n → F128) (d : O.Data) :
    let S := (Hosted.symbolicSummand O b).recordChallenges
    (S.fixStmts r x).2 = x.2 ++ List.ofFn r ∧ (S.fixOracles r).f d = d := by
  induction n with
  | zero => simp only [List.ofFn_zero, List.append_nil]; exact ⟨rfl, rfl⟩
  | succ n ih =>
    let S := (Hosted.symbolicSummand O b).recordChallenges
    obtain ⟨stmt, data⟩ := ih (S.fixStmt (r 0) x) (Fin.tail r)
    refine ⟨stmt.trans ?_, data⟩
    simp only [S, Summand.recordChallenges, List.ofFn_succ, List.append_assoc, List.singleton_append]
    rfl

/-- A bounded Mathlib polynomial has the same evaluation as the input to the symbolic loop. -/
private theorem bounded_eval {n b : ℕ} (f : MvPolynomial (Fin n) F128)
    (deg : ∀ i, f.degreeOf i ≤ b) (r : Fin n → F128) :
    (Hosted.boundedInput b f).val.eval r = MvPolynomial.eval r f := by
  rw [Hosted.boundedInput, dite_eq_left deg, CPoly.eval_equiv, ← CPoly.coe_polyRingEquiv]
  exact congrArg (MvPolynomial.eval r) (RingEquiv.apply_symm_apply _ _)

/-- A scheduled loop tests a cube sum against the value at its recorded point. -/
theorem Checked.scheduled (b n : ℕ) (ds : Fin n → ℕ) (full : ∀ i, ds i = b)
    (f : O.Data → MvPolynomial (Fin n) F128) (deg : ∀ d i, (f d).degreeOf i ≤ b)
    (t : F128) (d : O.Data) (gate : O.Data → Prop) :
    Checked (Hosted.scheduledSumcheck (Hosted.symbolicSummand O b).recordChallenges
      (Hosted.degreeLeftOf ds) n Unit (t, (fun data => Hosted.boundedInput b (f data), [])))
      d (gate d ∧ t = Hosted.cubeSum (f d))
      (fun out data => gate data ∧ out.1 =
        MvPolynomial.eval (Hosted.pointOfChallenges n out.2.2) (f data))
      (Hosted.scheduledRbrError b (Hosted.degreeLeftOf ds) n) := by
  let S := (Hosted.symbolicSummand O b).recordChallenges
  let x := (fun data => Hosted.boundedInput b (f data), ([] : List F128))
  by_cases ok : gate d
  case neg =>
    refine Checked.impossible fun tr h => ok ?_
    obtain ⟨r, _, data⟩ := scheduled_fixes S (Hosted.degreeLeftOf ds) n (t, x) d tr
    exact (data.trans (symbolic_fixes b n x r d).2) ▸ (show gate _ from h.1)
  apply Checked.of_sound (scheduled_sound S n ds full)
  · intro h
    refine ⟨ok, ((S.mem_language ![0, 1] t x d).mp h).symm.trans ?_⟩
    exact Finset.sum_congr rfl fun _ _ => bounded_eval _ (deg d) _
  · intro tr h
    obtain ⟨r, stmt, data⟩ := scheduled_fixes S (Hosted.degreeLeftOf ds) n (t, x) d tr
    obtain ⟨record, same⟩ := symbolic_fixes b n x r d
    have point : Hosted.pointOfChallenges n (S.fixStmts r x).2 = r := by
      rw [record]
      funext i
      simp [x, Hosted.pointOfChallenges, List.getD]
    replace h := h.2
    erw [stmt, point, data, same] at h
    apply (S.mem_language_zero ![0, 1] _ _ _).mpr
    erw [stmt, data, S.eval_poly_fixStmts_fixOracles]
    exact (bounded_eval _ (deg d) r).trans h.symm

end BinaryJoltQed.Piop.Router.Slots
