import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Layer.Cube
import ArkLib.Interactive.Choreo.CompletenessError

/-!
# Reading the polynomial and the challenges of a layer from its Sum-check

The degree-four Sum-check reduces the layer claim to one polynomial evaluation at the
verifier's challenges.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.LayerProof

open CPoly Interactive Interaction Sumcheck BF128Ghash OracleComp
open scoped ENNReal

local notation "F" => ConcreteBF128Ghash

attribute [local instance] fieldComparison lawfulFieldComparison

variable (B : OracleBundle) {n : ℕ}

/-- The recorded challenges append to the existing list in draw order. -/
private theorem record_eq (r : Fin n → F) (x : (layerSummand B).Stmt n) :
    ((layerSummand B).fixStmts r x).2 = x.2 ++ List.ofFn r := by
  induction n with
  | zero => simp [Summand.fixStmts]
  | succ n ih =>
    rw [Summand.fixStmts, ih, List.ofFn_succ]
    change (x.2 ++ [r 0]) ++ _ = _
    rw [List.append_assoc]
    rfl

/-- The layer's symbolic summand never changes oracle data. -/
private theorem fixed_data (r : Fin n → F) (d : B.Data) :
    ((layerSummand B).eqFactored.fixOracles r).f d = d := by
  rw [Summand.fixOracles_eqFactored]
  induction n with
  | zero => rfl
  | succ n ih => exact ih (Fin.tail r)

/-- The challenges in an encoded layer transcript, ordered from the first variable. -/
def challenges : (k : ℕ) → OracleTranscript (layerCodec.sumcheckProtocolSpec k) → Fin k → F
  | 0, _ => Fin.elim0
  | k + 1, ⟨_, r, tr⟩ => Fin.cons r (challenges k tr)

/-- Decoding preserves each draw. -/
private theorem decoded_challenges (x : F × (layerSummand B).eqFactored.Stmt n)
    (tr : OracleTranscript (layerCodec.sumcheckProtocolSpec n)) :
    sumcheckChallenges F 4 n ((layerSummand B).eqFactored.decodeTranscript layerCodec n x tr) =
      challenges n tr := by
  induction n with
  | zero => rfl
  | succ n ih =>
    obtain ⟨m,r,tr⟩ := tr
    rw [WeightedSummand.decodeTranscript, sumcheckChallenges, challenges]
    rw [ih]

/-- Given the parent point and claim, decoding is independent of the summand. -/
private theorem decoded_eq (t : F) (τ : Fin n → F) (x y : (layerSummand B).Stmt n)
    (tr : OracleTranscript (layerCodec.sumcheckProtocolSpec n)) :
    (layerSummand B).eqFactored.decodeTranscript layerCodec n (t,x,τ) tr =
    (layerSummand B).eqFactored.decodeTranscript layerCodec n (t,y,τ) tr := by
  induction n generalizing t with
  | zero => rfl
  | succ n ih =>
    obtain ⟨m,r,tr⟩ := tr
    rw [WeightedSummand.decodeTranscript, WeightedSummand.decodeTranscript]
    simp only [Summand.eqFactored_fixStmt]
    erw [ih _ _ _ ((layerSummand B).fixStmt r y)]
    rfl

/-- Every polynomial's terminal claim is its evaluation at the recorded draws. -/
private theorem terminal_iff (t : F) (τ : Fin n → F) (g : B.Data → Sumcheck.Input F 4 n)
    (d : B.Data) (tr : OracleTranscript (layerCodec.sumcheckProtocolSpec n)) :
    let e := ((layerSummand B).eqFactored.sumcheckWith layerCodec n Unit (t, (g, []), τ)).eval d tr
    e.2 ∈ (layerSummand B).eqFactored.language 0 ↔
      (g d).val.eval (challenges n tr) = e.2.1.1 := by
  dsimp only
  erw [WeightedSummand.eval_sumcheckWith, WeightedSummand.eval_sumcheckWith_output,
      decoded_challenges]
  exact (layerSummand B).mem_eqFactored_language_fixStmts _ _ _ _ _

/-- The final statement records exactly the transcript challenges. The symbolic
summand leaves the oracle unchanged. -/
private theorem recorded_output (claim : F) (point : Fin n → F)
    (polynomial : B.Data → Sumcheck.Input F 4 n) (data : B.Data)
    (tr : OracleTranscript (layerCodec.sumcheckProtocolSpec n)) :
    let result := ((layerSummand B).eqFactored.sumcheckWith layerCodec n Unit
      (claim, (polynomial, []), point)).eval data tr
    result.2.2 = data ∧ Hosted.pointOfChallenges n result.2.1.2.1.2 = challenges n tr := by
  dsimp only
  erw [WeightedSummand.eval_sumcheckWith, WeightedSummand.eval_sumcheckWith_output,
    decoded_challenges, fixed_data, Summand.eqFactored_fixStmts, record_eq, List.nil_append]
  refine ⟨rfl, ?_⟩
  funext i
  simp [Hosted.pointOfChallenges, List.getD, i.isLt]

/-- The loop records all draws and preserves the oracle data even upon rejection. -/
theorem rounds_info {m q : ℕ} (s : ExponentSchedule m) (b : B.Data → ℕ → ℕ → Bool)
    (p : Fin m → ZMod q) (l : ℕ) (x : LayerState s l)
    (d : B.Data) (tr : OracleTranscript (layerCodec.sumcheckProtocolSpec (s.parentVars l))) :
    let e := (layerRounds s B b p l x).eval d tr
    e.2.2 = d ∧ e.2.1.point = challenges (s.parentVars l) tr := by
  unfold layerRounds
  dsimp only
  erw [Choreo.eval_mapStmt]
  dsimp only
  exact recorded_output B x.claim x.point (fun data => layerProduct s p (b data) l) d tr

/-- Two summands with the same parent point and claim give the same checks and
terminal claim, since their transcripts decode to the same round polynomials. -/
private theorem checks_and_claim (claim : F) (point : Fin n → F)
    (left right : (layerSummand B).Stmt n) (data : B.Data)
    (tr : OracleTranscript (layerCodec.sumcheckProtocolSpec n)) :
    let loop := (layerSummand B).eqFactored.sumcheckWith layerCodec n Unit
    let first := (loop (claim, left, point)).eval data tr
    let second := (loop (claim, right, point)).eval data tr
    first.1 = second.1 ∧ first.2.1.1 = second.2.1.1 := by
  let summand := (layerSummand B).eqFactored
  let decoded := summand.decodeTranscript layerCodec n (claim, right, point) tr
  have evaluation (statement : (layerSummand B).Stmt n) :=
    summand.eval_sumcheckWith layerCodec n Unit (claim, statement, point) data tr
  have first := evaluation left
  rw [decoded_eq B claim point left right tr] at first
  have checks (statement : (layerSummand B).Stmt n) :=
    summand.eval_sumcheckWith_checks n Unit (claim, statement, point) data decoded
  have target (statement : (layerSummand B).Stmt n) :=
    summand.eval_sumcheckWith_target n Unit (claim, statement, point) data decoded
  dsimp only
  rw [first, evaluation right]
  exact ⟨(checks left).trans (checks right).symm, (target left).trans (target right).symm⟩

/-- Physical reads leave the verifier's checks and scalar claim unchanged. -/
private theorem rounds_agree {m q : ℕ} (s : ExponentSchedule m) (b : B.Data → ℕ → ℕ → Bool)
    (p : Fin m → ZMod q) (l : ℕ) (x : LayerState s l)
    (g : B.Data → Sumcheck.Input F 4 (s.parentVars l))
    (d : B.Data) (tr : OracleTranscript (layerCodec.sumcheckProtocolSpec (s.parentVars l))) :
    let e := (layerRounds s B b p l x).eval d tr
    let e' := ((layerSummand B).eqFactored.sumcheckWith layerCodec _ Unit
      (x.claim, (g, []), x.point)).eval d tr
    e.1 = e'.1 ∧ e.2.1.claim = e'.2.1.1 := by
  unfold layerRounds
  dsimp only
  erw [Choreo.eval_mapStmt]
  exact checks_and_claim B x.claim x.point (fun data => layerProduct s p (b data) l, [])
    (g, []) d tr

variable {m q : ℕ} (s : ExponentSchedule m) (b : B.Data → ℕ → ℕ → Bool)
    (p : Fin m → ZMod q) (l : ℕ)

/-- The weighted loop is sound for any symbolic degree-four summand. -/
theorem rounds_sound (g : B.Data → Sumcheck.Input F 4 (s.parentVars l)) :
    (Choreo.oracleVerifier (layerRounds s B b p l)).rbrSoundnessUsing
      {x | ((x.1.claim, (g, []), x.1.point), x.2) ∈
        (layerSummand B).eqFactored.language (s.parentVars l)}
      {x | (g x.2).val.eval x.1.point = x.1.claim}
      ⟨Choreo.uniformDraw (layerCodec.sumcheckProtocolSpec (s.parentVars l))⟩
      (layerCodec.sumcheckRbrError (s.parentVars l)) := by
  let S := (layerSummand B).eqFactored
  let k := s.parentVars l
  let proj (x : LayerState s l × B.Data) : (F × S.Stmt k) × (S.Oracle k).Data :=
    ((x.1.claim, (g, []), x.1.point), x.2)
  obtain ⟨sf, hb⟩ := (OracleVerifier.rbrSoundnessUsing_iff _ _ _ _ _).mp
    (S.sumcheckWith_rbrSoundness layerCodec k)
  refine (OracleVerifier.rbrSoundnessUsing_iff _ _ _ _ _).mpr ⟨{
    toFun := fun spine history x => sf.toFun spine history (proj x)
    emptyTranscript := fun x => sf.emptyTranscript (proj x)
    proverMove := fun spine history x => sf.proverMove spine history (proj x)
    fullTranscript := ?_
  }, fun x hx => hb (proj x) hx⟩
  rintro spine history ⟨x,d⟩ hbad hacc
  apply sf.fullTranscript spine history (proj (x,d)) hbad
  let tr := PartialTranscriptAt.complete oracleRoles spine history
  obtain ⟨hc, ho⟩ := (Choreo.oracleVerifier_validAcceptance_iff _ x d tr _).mp hacc
  obtain ⟨checks, claim⟩ := rounds_agree B s b p l x g d tr
  obtain ⟨data, point⟩ := rounds_info B s b p l x d tr
  refine (Choreo.oracleVerifier_validAcceptance_iff _ _ _ _ _).mpr ⟨?_, ?_⟩
  · exact checks ▸ hc
  · apply (terminal_iff B x.claim x.point g d tr).mpr
    change (g _).val.eval _ = _ at ho
    rw [data, point, claim] at ho
    exact ho

/-- Honest rounds compute the product and preserve every assertion on the data. -/
theorem rounds_complete (P : B.Data → Prop) :
    let g := fun d => layerProduct s p (b d) l
    Choreo.PerfectlyComplete (layerRounds s B b p l)
      {x | P x.1.2 ∧ ((x.1.1.claim, (g, []), x.1.1.point), x.1.2) ∈
        (layerSummand B).eqFactored.language (s.parentVars l)}
      {x | P x.1.2 ∧ (g x.1.2).val.eval x.1.1.point = x.1.1.claim} := by
  intro g
  rintro ⟨x,d⟩ w ⟨hp,hx⟩ obs hobs
  let S := (layerSummand B).eqFactored
  let k := s.parentVars l
  let init : F × S.Stmt k := (x.claim, (g, []), x.point)
  let script := S.sumcheckWith layerCodec k Unit init
  have info := rounds_info B s b p l x d obs.1
  have out := Choreo.jointRunAux_claim_eq_evalClaim (layerRounds s B b p l x) w d true obs hobs
  unfold Choreo.jointRun layerRounds at hobs
  dsimp only at hobs
  erw [Choreo.jointRunAux_mapStmt, support_map] at hobs
  obtain ⟨o, ho, rfl⟩ := hobs
  have hc := S.sumcheckWith_perfectlyComplete layerCodec k
    (fun _ => (layerSummand B).eqFactored_omitCoeff_zero_lawful)
    (fun _ _ _ (_ : Unit) => True) (by intro; intros; trivial)
    (init,d) w ⟨hx,trivial⟩ o ho
  refine ⟨congrArg (Option.map _) hc.1, ?_⟩
  have ho' : o.2.1.1 ∈ S.language 0 := hc.2.1
  rw [Choreo.jointRunAux_claim_eq_evalClaim script w d true o ho] at ho'
  dsimp only [Choreo.evalClaim] at ho' out info
  have terminal := (terminal_iff B x.claim x.point g d o.1).mp ho'
  have returned := (congrArg Prod.snd out).trans info.1
  have point := (congrArg (fun result => result.1.point) out).trans info.2
  have claim := (congrArg (fun result => result.1.claim) out).trans
    (rounds_agree B s b p l x g d o.1).2
  dsimp only at returned point claim
  simp only [Set.mem_ofPred_eq]
  erw [returned, point, claim]
  exact ⟨hp, terminal⟩

end BinaryJoltQed.Piop.Integer.LayerProof
