import BinaryJoltQed.Piop.Hosted.Defs.Protocol
import ArkLib.Data.MvPolynomial.NestedEvaluationTree
import ArkLib.Interactive.Choreo.Soundness
import ArkLib.Interactive.Security.RoundByRound.Tree

/-!
# Polynomial windows of a scheduled Sum-check

Interpolation bounds the probability that a nonzero polynomial vanishes on a contiguous window
of the host challenges.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge.HostProofs

open Interactive Interaction Hosted Verifier.Transcript MvPolynomial OracleComp
open scoped ENNReal ProbabilityTheory

variable {O : OracleBundle} {s : NativeShape} {ms : List MemberShape}

/-- The verifier's challenges in draw order, independent of the prover's messages. -/
private def roundPoint (b : ℕ) (d : ℕ → ℕ) :
    (n : ℕ) → OracleTranscript (scheduledSumcheckProtocolSpec b d n) → Fin n → F128
  | 0, _ => Fin.elim0
  | n + 1, ⟨_, ch, tr⟩ => Fin.cons ch (roundPoint b d n tr)

/-- The scheduled loop appends the draws in order to the challenge list. -/
private lemma rounds_list (s : NativeShape) (ms : List MemberShape) (d : ℕ → ℕ) (n : ℕ)
    (x : F128 × (hostSummand O s ms).Stmt n) (data : O.Data)
    (tr : OracleTranscript (scheduledSumcheckProtocolSpec (hostDegreeBound s ms) d n)) :
    ((scheduledSumcheck (hostSummand O s ms) d n Unit x).eval data tr).2.1.2.2 =
      x.2.2 ++ List.ofFn (roundPoint _ d n tr) := by
  induction n with
  | zero => simp; rfl
  | succ n ih =>
    rcases tr with ⟨msg, ch, tr⟩
    let step := (hostSummand O s ms).roundWith ![0, 1]
      (scheduledCodec (hostDegreeBound s ms) (d n)) n Unit x
    let tail := scheduledSumcheck (hostSummand O s ms) d n Unit
    have h := Choreo.eval_bind step tail data ⟨msg, ch, ⟨⟩⟩ tr
    refine Eq.trans (congrArg (fun z => z.2.1.2.2) h)
      ((ih (step.eval data ⟨msg, ch, ⟨⟩⟩).2.1 tr).trans ?_)
    change F128 at ch
    change (x.2.2 ++ [ch]) ++ _ = _
    simp [roundPoint, List.ofFn_succ]

/-- Each remaining challenge needs one more distinct point than its degree bound. -/
def arity (d : ℕ → ℕ) (n : ℕ) (i : Fin n) := d (n - 1 - i.val) + 1

/-- A full interpolation tree witnesses vanishing for the remaining challenges. -/
def certifies (d : ℕ → ℕ) (n : ℕ) (g : (Fin n → F128) → F128) : Prop :=
  ∃ tree : NestedEvaluationTree F128 n (arity d n), tree.IsDistinct ∧ tree.Vanishes g

/-- More than the degree bound many successful children give a successful parent. -/
lemma certify_bound (d : ℕ → ℕ) (n : ℕ) (g : (Fin (n+1) → F128) → F128)
    (h : ¬ certifies d (n+1) g) :
    Pr{let x ← $ᵗ F128}[certifies d n (fun p => g (Fin.cons x p))] ≤
      ((((d n : ℕ) : NNReal) / Fintype.card F128 : NNReal) : ℝ≥0∞) := by
  classical
  let good := fun x => certifies d n (fun p => g (Fin.cons x p))
  let labels := Finset.univ.filter good
  have size : labels.card ≤ d n := by
    by_contra! hcard
    apply h
    let e : Fin (d n + 1) → labels := fun i => labels.equivFin.symm (Fin.castLE hcard i)
    have hinj : Function.Injective (fun i => (e i).val) := by
      intro i j hij
      have he := labels.equivFin.symm.injective (show e i = e j from Subtype.ext hij)
      exact Fin.ext (congrArg (@Fin.val labels.card) he)
    have success (i) : good (e i).val := (Finset.mem_filter.mp (e i).property).2
    have htail : Fin.tail (arity d (n + 1)) = arity d n := by
      funext i
      simp only [Fin.tail, arity, Fin.val_succ]
      congr 2
      omega
    have children (i) : ∃ t : NestedEvaluationTree F128 n (Fin.tail (arity d (n+1))),
        t.IsDistinct ∧ t.Vanishes (fun p => g (Fin.cons (e i).val p)) := by
      rw [htail]
      exact success i
    choose trees htrees using children
    exact ⟨.node (fun i => (e i).val) trees, ⟨hinj, fun i => (htrees i).1⟩,
      fun i => (htrees i).2⟩
  rw [SampleableType.prEvent_uniformSample, ENNReal.coe_div (by positivity)]
  simp only [ENNReal.coe_natCast]
  exact ENNReal.div_le_div_right (Nat.cast_le.mpr size) _


/-- The interpolation certificate on the remaining loop is a round-by-round state. -/
private lemma rounds_tree (s : NativeShape) (ms : List MemberShape) (b : ℕ) (d : ℕ → ℕ)
    (n : ℕ) (g : (Fin n → F128) → F128)
    (accepts : OracleTranscript (PFunctor.FreeM.append (scheduledSumcheckProtocolSpec b d n)
      fun _ => hostTerminalProtocolSpec s ms) → Prop)
    (h : ∀ tr tail, accepts (Generic.Transcript.append (scheduledSumcheckProtocolSpec b d n)
        (fun _ => hostTerminalProtocolSpec s ms) tr tail) →
      g (roundPoint b d n tr) = 0) :
    Nonempty (RBRSoundnessTree oracleRoles
      (PFunctor.FreeM.append (scheduledSumcheckProtocolSpec b d n)
        fun _ => hostTerminalProtocolSpec s ms)
      (certifies d n g) accepts ⟨Choreo.uniformDraw _⟩
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (scheduledSumcheckProtocolSpec b d n)
        (fun _ => hostTerminalProtocolSpec s ms) (scheduledRbrError b d n) fun _ _ => 0)) := by
  induction n with
  | zero =>
    refine ⟨.messageKeep fun v => .messageKeep fun w => .done fun hfalse hacc => hfalse ?_⟩
    exact ⟨.leaf, trivial, h ⟨⟩ ⟨v, w, ⟨⟩⟩ hacc⟩
  | succ n ih =>
    refine ⟨.messageKeep fun msg => ?_⟩
    refine .oracleChallenge (C := F128) (rest := PFunctor.FreeM.append
      (scheduledSumcheckProtocolSpec b d n) fun _ => hostTerminalProtocolSpec s ms)
      (fun ch => certifies d n (fun y => g (Fin.cons ch y))) ?_ fun ch => ?_
    · exact certify_bound d n g
    exact Classical.choice (ih (fun y => g (Fin.cons ch y)) (fun tr => accepts ⟨msg, ch, tr⟩)
      fun tr tail => h ⟨msg, ch, tr⟩ tail)

/-- A host output uses the challenges of the scheduled rounds, in order. -/
private lemma host_point (native : NativePart O s) (members : HostedMembers O ms)
    (claims) (data : O.Data) (weights : Fin (s.claimCount + ms.length) → F128)
    (tr : OracleTranscript (hostRoundsProtocolSpec s ms))
    (tail : OracleTranscript (hostTerminalProtocolSpec s ms)) :
    ((hostProtocol native members claims).eval data ⟨weights,
      Generic.Transcript.append (hostRoundsProtocolSpec s ms)
        (fun _ => hostTerminalProtocolSpec s ms) tr tail⟩).2.1.1 =
      roundPoint _ _ _ tr := by
  unfold hostProtocol
  have replace (x : F128 × (hostSummand O s ms).Stmt (hostRounds s ms))
      (hx : x.2.2 = []) :
      pointOfChallenges (hostRounds s ms)
        (((scheduledSumcheck (hostSummand O s ms) (degreeLeftOf (degreeSchedule s ms))
          (hostRounds s ms) Unit x).eval data tr).2.1.2.2) = roundPoint _ _ _ tr := by
    rw [rounds_list, hx, List.nil_append]
    funext i
    simp [pointOfChallenges, List.getD, i.isLt]
  let t := Generic.Transcript.append (hostRoundsProtocolSpec s ms)
    (fun _ => hostTerminalProtocolSpec s ms) tr tail
  have htr : (⟨weights, t⟩ : OracleTranscript (hostProtocolSpec s ms)) =
      Generic.Transcript.append (roles := oracleRoles)
        (Batching.combineClaimsProtocolSpec (Fin (s.claimCount + ms.length) → F128))
        (fun _ => PFunctor.FreeM.append (hostRoundsProtocolSpec s ms)
          fun _ => hostTerminalProtocolSpec s ms) ⟨weights, ⟨⟩⟩ t := rfl
  rw [htr, Choreo.eval_bind]
  dsimp only [t]
  erw [Choreo.eval_bind]
  dsimp only
  rcases tail with ⟨v, w, ⟨⟩⟩
  apply replace
  rfl

/-- A nonzero polynomial of a contiguous window cannot vanish at the host point
unless some challenge exceeds its per-round error event. -/
def host_window_tree (native : NativePart O s) (members : HostedMembers O ms) (claims)
    (data : O.Data) {r offset : ℕ} (p : MvPolynomial (Fin r) F128)
    (f : Fin r → Fin (hostRounds s ms)) (hf : ∀ i, (f i).val = offset + i.val)
    (hd : ∀ i, p.degreeOf i ≤ degreeSchedule s ms (f i)) (hp : p ≠ 0) :
    RBRSoundnessTree oracleRoles (hostProtocolSpec s ms) False
      (fun tr => eval (((hostProtocol native members claims).eval data tr).2.1.1 ∘ f) p = 0)
      ⟨Choreo.uniformDraw (hostProtocolSpec s ms)⟩ (hostRbrError s ms) := by
  let d := degreeLeftOf (degreeSchedule s ms)
  let g := fun y : Fin (hostRounds s ms) → F128 => eval (y ∘ f) p
  have hfalse : ¬ certifies d (hostRounds s ms) g := by
    rintro ⟨tree, ht, hv⟩
    apply hp
    refine NestedEvaluationTree.eq_zero_of_vanishes_comp (fun i => Nat.succ_pos _)
      tree p f hf (fun i => ?_) ht hv
    have hlt : hostRounds s ms - 1 - (f i).val < hostRounds s ms := by
      have := (f i).isLt
      omega
    apply Nat.lt_succ_of_le
    refine (hd i).trans_eq ?_
    simp only [d, degreeLeftOf, dite_eq_left hlt]
    exact congrArg (degreeSchedule s ms) (Fin.ext (by dsimp; omega))
  refine .oracleChallenge (fun _ => False) (by intro; simp) fun weights => ?_
  refine RBRSoundnessTree.weaken (curState := certifies d (hostRounds s ms) g)
    (fun _ => hfalse) (fun _ h => h) ?_
  refine Classical.choice (rounds_tree s ms (hostDegreeBound s ms) d (hostRounds s ms)
    g _ ?_)
  intro tr tail hacc
  rw [host_point] at hacc
  exact hacc

end BinaryJoltQed.Piop.Integer.Bridge.HostProofs
