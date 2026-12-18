import BinaryJoltQed.Piop.Hosted.Proofs.Batch

/-! # Security of the prefix and its native continuation

The tail checks the exit value. The residual stays pending throughout the tail. Only the
honest run also carries the truth of the exit value as an invariant.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Hosted

open scoped Interactive.Choreo.ProtocolNotation ENNReal
open Interactive Interaction OracleComp Verifier.Transcript PFunctor FreeM

variable {O : OracleBundle} {shape : NativeShape} {shapes : List MemberShape}

/-- The part of the prefix claim that the tail does not check. -/
private def residual (members : HostedMembers O shapes) (weights : Weights shape shapes)
    {exit : ℕ} (head : Fin exit → F128) (r : F128) (d : O.Data) : Prop :=
  r = ∑ i, memberWeight weights i *
    MvPolynomial.eval head (prefixMemberPolynomial exit (members i) d)

/-- The native report and the two terminal checks. -/
private def prefixReport (native : NativePart O shape) (weights : Weights shape shapes)
    {exit : ℕ} (head : Fin exit → F128) (value r : F128) :
    Step O (Final O (nativeMaxDegree shape)) (PrefixOutput shape shapes)
      (OracleProtocolSpec.message (Fin shape.valueCount → F128) fun _ =>
        OracleProtocolSpec.done) :=
  protocol
    input (finalClaim, (_, tailChallenges)), oracles data
    prover sends nativeValues : Fin shape.valueCount → F128 :=
      native.values data (prefixPoint exit head
        (pointOfChallenges (shape.rounds - exit) tailChallenges))
    verifier checks "prefix shape" : PrefixShape shape shapes exit
    verifier checks "continued claim" : finalClaim =
      ∑ claim : Fin shape.claimCount, nativeWeight weights claim *
        native.term (prefixPoint exit head
          (pointOfChallenges (shape.rounds - exit) tailChallenges)) nativeValues claim
    output (prefixPoint exit head (pointOfChallenges (shape.rounds - exit) tailChallenges),
      weights, nativeValues, value, r), oracles data

/-- With true native values the continued check evaluates the tail polynomial. -/
private theorem tailCheck (native : NativePart O shape) (members : HostedMembers O shapes)
    (agree : NativeTermsAgree native) {exit : ℕ} (hs : PrefixShape shape shapes exit)
    (weights : Weights shape shapes) (head : Fin exit → F128)
    (tail : Fin (shape.rounds - exit) → F128) (d : O.Data) :
    let point := prefixPoint (rounds := shape.rounds) exit head tail
    MvPolynomial.eval tail (prefixTailPolynomial native shapes exit weights head d) =
      ∑ i, nativeWeight weights i * native.term point (native.values d point) i := by
  dsimp only
  rw [((prefixSum native members exit hs.2.2.2.le weights d).2 head).2 tail]
  exact Finset.sum_congr rfl fun i _ => congrArg (_ * ·) (agree d _ i).symm

/-- The continuation tests the exit value while preserving the members' residual. -/
private theorem continuationSecure (native : NativePart O shape) (members : HostedMembers O shapes)
    (agree : NativeTermsAgree native) {exit : ℕ} (hs : PrefixShape shape shapes exit)
    (weights : Weights shape shapes) (head : Fin exit → F128) (value r : F128) :
    let P := prefixTailPolynomial native shapes exit weights head
    let schedule := prefixTailDegreeSchedule shape exit
    Secure True (fun _ : Unit => (runRounds (O := O) (nativeMaxDegree shape) schedule P value).bind
      (prefixReport native weights head value r))
      {q | residual members weights head r q.2 ∧ value = cubeSum (P q.2)}
      (prefixOutputLanguage native members exit) (prefixSoundnessOutputLanguage native members exit)
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (prefixTailProtocolSpec shape exit)
        (fun _ => OracleProtocolSpec.message (Fin shape.valueCount → F128) fun _ =>
          OracleProtocolSpec.done)
        (scheduledRbrError (nativeMaxDegree shape) (degreeLeftOf schedule) (shape.rounds - exit))
        fun _ _ => 0) := by
  dsimp only
  let P := prefixTailPolynomial native shapes exit weights head
  let R := residual members weights head r
  let schedule := prefixTailDegreeSchedule shape exit
  let loop := runRounds (O := O) (nativeMaxDegree shape) schedule P
  let report := prefixReport native weights head value r
  have rounds (A : O.Data → Prop) := roundsSecure (O := O) (bound := nativeMaxDegree shape)
    True schedule P A (fun _ => nativeMaxDegreePos shape) (fun _ => le_rfl)
    (prefixTailDegree native shapes exit weights head)
  constructor
  · intro _
    let honest := fun d => R d ∧ value = cubeSum (P d)
    have hc := (rounds honest).complete trivial
    have hreport : Choreo.PerfectlyComplete report
        {q | q.1 ∈ finalLanguage (O := O) (nativeMaxDegree shape) P honest}
        {q | q.1 ∈ prefixOutputLanguage native members exit} := by
      rintro ⟨⟨t,x,ch⟩,d⟩ w ⟨⟨hr, he⟩, ht⟩ obs hobs
      have hcheck := ht.trans (tailCheck native members agree hs weights head
        (pointOfChallenges (shape.rounds - exit) ch) d)
      dsimp only at hcheck
      simp only [report, prefixReport, Choreo.jointRun, Choreo.withInputOracles,
        Choreo.jointRunAux_send, Choreo.jointRunAux_finish, mem_support_bind_iff,
        Choreo.support_liftUnif, Choreo.support_simulateQ_liftChalMessage,
        mem_support_pure_iff] at hobs
      obtain ⟨_, rfl, _, rfl, rfl⟩ := hobs
      simp only [Choreo.VerifierComp.eval_monadBind, Choreo.VerifierComp.eval_check,
        Choreo.VerifierComp.eval_monadPure, OracleMap.weaken, Choreo.PrefixOf.map, OracleMap.comp,
        OracleMap.id, Function.comp_apply, hs, hcheck, decide_true, List.append_nil,
        List.cons_append, List.nil_append, List.all_cons, List.all_nil, Bool.and_true, ite_true]
      refine ⟨trivial, ⟨rfl, ?_⟩, ?_⟩
      · dsimp only
        rw [prefixHeadPoint hs.2.2.2.le]
        exact hr
      · dsimp only
        rw [prefixHeadPoint hs.2.2.2.le]
        exact he
    rintro ⟨_, d⟩ w ⟨hr, he⟩
    exact hc.bind hreport (value, d) w ⟨⟨hr, he⟩, he⟩
  · have hreport : (Choreo.oracleVerifier report).rbrSoundnessUsing
        (finalLanguage (O := O) (nativeMaxDegree shape) P R)
        (prefixSoundnessOutputLanguage native members exit) ⟨Choreo.uniformDraw _⟩
        (fun _ => 0) := by
      refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨⟨t,x,ch⟩,d⟩ hx =>
        .messageKeep fun values => .done fun _ hacc => hx ?_
      rw [Choreo.oracleVerifier_validAcceptance_iff] at hacc
      let tail := pointOfChallenges (shape.rounds - exit) ch
      have hv : values = native.values d (prefixPoint exit head tail) := hacc.2.1
      have hr : residual members weights (prefixHead exit
          (prefixPoint (rounds := shape.rounds) exit head tail)) r d := hacc.2.2
      rw [prefixHeadPoint hs.2.2.2.le] at hr
      subst values
      refine ⟨hr, Eq.trans ?_ (tailCheck native members agree hs weights head tail d).symm⟩
      exact of_decide_eq_true (hacc.1 _ (List.mem_cons_of_mem _ List.mem_cons_self))
    refine specializeSound (s := fun _ : Unit => fun t => (loop t).bind report)
      (mid := fun _ => {q | R q.2 ∧ q.1 = cubeSum (P q.2)})
      (fun _ => value) (fun _ _ => id) fun _ => ?_
    rw [Choreo.uniformDraw_append]
    exact Choreo.rbrSoundnessUsing_bind loop report (rounds R).sound hreport

/-- The state passed to the prover at the exit. -/
private abbrev HeadResult (O : OracleBundle) (shape : NativeShape) (shapes : List MemberShape)
    (exit : ℕ) := Final O (Finset.univ.sup (prefixDegreeSchedule shape shapes exit))

/-- The native rounds and the report after the prover chooses an exit value. -/
private def afterExit (native : NativePart O shape) (exit : ℕ) (weights : Weights shape shapes) :
    Step O (HeadResult O shape shapes exit × F128) (PrefixOutput shape shapes)
      ((prefixTailProtocolSpec shape exit).append fun _ =>
        OracleProtocolSpec.message (Fin shape.valueCount → F128) fun _ =>
          OracleProtocolSpec.done) :=
  fun x =>
    let head := pointOfChallenges exit x.1.2.2
    (runRounds (O := O) (nativeMaxDegree shape) (prefixTailDegreeSchedule shape exit)
      (prefixTailPolynomial native shapes exit weights head) x.2).bind
      (prefixReport native weights head x.2 (x.1.1 - x.2))

/-- The exit message and the native continuation. -/
private def atExit (native : NativePart O shape) (exit : ℕ) (weights : Weights shape shapes) :
    Step O (HeadResult O shape shapes exit) (PrefixOutput shape shapes)
      (OracleProtocolSpec.message F128 fun _ =>
        (prefixTailProtocolSpec shape exit).append fun _ =>
          OracleProtocolSpec.message (Fin shape.valueCount → F128) fun _ =>
            OracleProtocolSpec.done) :=
  fun x => Choreo.send (P' := fun _ => Unit) F128
    (fun w d => pure ⟨cubeSum (prefixTailPolynomial native shapes exit weights
      (pointOfChallenges exit x.2.2) d), w⟩) (fun value => afterExit native exit weights (x, value))

/-- Prefix rounds followed by the exit and native continuation. -/
private def afterDraw (native : NativePart O shape) (members : HostedMembers O shapes)
    (exit : ℕ) (weights : Weights shape shapes) :=
  fun t => (runRounds (O := O) (Finset.univ.sup (prefixDegreeSchedule shape shapes exit))
    (prefixDegreeSchedule shape shapes exit)
    (prefixHeadPolynomial native members exit weights) t).bind (atExit native exit weights)

/-- A true exit value and a true residual give exactly the claim at the prefix point. -/
private theorem exitSecure (native : NativePart O shape) (members : HostedMembers O shapes)
    (agree : NativeTermsAgree native) {exit : ℕ} (hs : PrefixShape shape shapes exit)
    (weights : Weights shape shapes) :
    Secure True (atExit native exit weights)
      (finalLanguage (O := O) (Finset.univ.sup (prefixDegreeSchedule shape shapes exit))
        (prefixHeadPolynomial native members exit weights) (fun _ => True))
      (prefixOutputLanguage native members exit) (prefixSoundnessOutputLanguage native members exit)
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
        (OracleProtocolSpec.message F128 fun _ => OracleProtocolSpec.done)
        (fun _ => (prefixTailProtocolSpec shape exit).append fun _ =>
          OracleProtocolSpec.message (Fin shape.valueCount → F128) fun _ =>
            OracleProtocolSpec.done)
        (fun _ => 0) fun _ =>
        combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (prefixTailProtocolSpec shape exit)
          (fun _ => OracleProtocolSpec.message (Fin shape.valueCount → F128) fun _ =>
            OracleProtocolSpec.done)
          (scheduledRbrError (nativeMaxDegree shape)
            (degreeLeftOf (prefixTailDegreeSchedule shape exit)) (shape.rounds - exit))
          fun _ _ => 0) := by
  let X := HeadResult O shape shapes exit
  let head := fun x : X => pointOfChallenges exit x.2.2
  let sendValue := fun (x : X) (d : O.Data) =>
    cubeSum (prefixTailPolynomial native shapes exit weights (head x) d)
  let mid : Set ((X × F128) × O.Data) := {q |
    residual members weights (head q.1.1) (q.1.1.1 - q.1.2) q.2 ∧
      q.1.2 = sendValue q.1.1 q.2}
  have split (x : X) (d : O.Data) : residual members weights (head x)
      (x.1 - sendValue x d) d ↔ x.1 =
        MvPolynomial.eval (head x) (prefixHeadPolynomial native members exit weights d) := by
    unfold residual sendValue
    rw [sub_eq_iff_eq_add', ((prefixSum native members exit hs.2.2.2.le weights d).2 (head x)).1]
  refine Secure.send (t := afterExit native exit weights) (mid := mid) sendValue
    (fun x d h => ⟨(split x d).mpr h.2, rfl⟩) ?_ ?_
  · rintro x value d ⟨hr, hv⟩
    change value = sendValue x d at hv
    subst value
    exact ⟨trivial, (split x d).mp hr⟩
  · refine Secure.specialize
      (s := fun x (_ : Unit) => afterExit native exit weights x)
      (mid := fun x => {q | (x, q.2) ∈ mid}) (fun _ => ()) (fun _ _ => Iff.rfl) ?_
    exact fun x => continuationSecure native members agree hs weights (head x.1)
      x.2 (x.1.1 - x.2)

/-- The full prefix reduction for shapes that pass the terminal shape check. -/
theorem prefixSecure (native : NativePart O shape) (members : HostedMembers O shapes)
    (exit : ℕ) (hs : PrefixShape shape shapes exit) (agree : NativeTermsAgree native) :
    Secure True (prefixProtocol native members exit)
      (hostInputLanguage native members) (prefixOutputLanguage native members exit)
      (prefixSoundnessOutputLanguage native members exit) (prefixRbrError shape shapes exit) := by
  let schedule := prefixDegreeSchedule shape shapes exit
  let P := prefixHeadPolynomial native members exit
  have head (c : Combined shape shapes) :=
    (roundsSecure (O := O) (bound := Finset.univ.sup schedule) True schedule (P c.2.1)
      (fun _ => True) (prefixHeadDegreePos shape shapes exit)
      (fun j => Finset.le_sup (f := schedule) (Finset.mem_univ j))
      (prefixHeadDegree native members exit hs c.2.1)).bind
      (exitSecure native members agree hs c.2.1)
  let s := fun c : Combined shape shapes => afterDraw native members exit c.2.1
  have rest := Secure.specialize (s := s)
    (input := combined native members)
    (mid := fun c => {q | True ∧ q.1 = cubeSum (P c.2.1 q.2)})
    (fun c => c.1) (fun c d => by
      change (True ∧ c.1 = cubeSum (prefixHeadPolynomial native members exit c.2.1 d)) ↔
        c.1 = c.2.1 ⬝ᵥ trueClaims native members d
      rw [true_and, prefixTarget native members exit hs]) head
  have full := (drawSecure True native members).bind rest
  have script : prefixProtocol native members exit =
      fun claims => (drawWeights (O := O) shape shapes claims).bind fun c => s c c.1 := rfl
  rw [script]
  unfold prefixRbrError
  exact full

/-- An invalid prefix shape fails a terminal check on every transcript. -/
theorem prefixRejects (native : NativePart O shape) (members : HostedMembers O shapes)
    (exit : ℕ) (bad : ¬ PrefixShape shape shapes exit) :
    ∀ claims d tr, ((prefixProtocol native members exit claims).eval d tr).1.all
      Choreo.VerifierCheck.holds = false := by
  refine rejectsBind (s := drawWeights (O := O) shape shapes)
    (t := fun c => afterDraw native members exit c.2.1 c.1) ?_
  intro c
  refine rejectsBind (s := runRounds (O := O)
    (Finset.univ.sup (prefixDegreeSchedule shape shapes exit))
    (prefixDegreeSchedule shape shapes exit) (prefixHeadPolynomial native members exit c.2.1))
    (t := atExit native exit c.2.1) ?_ c.1
  rintro x d ⟨value,tr⟩
  change F128 at value
  let head := pointOfChallenges exit x.2.2
  refine rejectsBind (s := runRounds (O := O) (nativeMaxDegree shape)
    (prefixTailDegreeSchedule shape exit) (prefixTailPolynomial native shapes exit c.2.1 head))
    (t := prefixReport native c.2.1 head value (x.1 - value)) ?_ value d tr
  rintro ⟨t,_,ch⟩ data ⟨values,_⟩
  change (decide (PrefixShape shape shapes exit) && _) = false
  rw [decide_eq_false bad, Bool.false_and]

end BinaryJoltQed.Piop.Hosted
