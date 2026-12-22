import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Router.Slots.Proofs.Virtual.Algebra
import BinaryJoltQed.Piop.Router.Slots.Proofs.Gathers
import BinaryJoltQed.Piop.Hosted.Proofs.Prefix
import ArkLib.Interactive.Choreo.Completeness

/-!
# Security of the epoch-1 slot prefix

The configured batch is complete into the honest outputs for every admitted gather list and exit
shape, and round-by-round sound into the outputs that later batches check for every gather list
and exit shape. With no gather it is the native batch behind the exit check. An exit with a
memory target and no gather fails that check on every transcript, as Rust returns `ProofShape`. The port fields add
no challenge, so the errors along any path sum to $36/2^{128}$, as without gathers.

## Main results

* `configured_complete`, `configured_rejects`, `configured_rbr_sound`,
  `configured_rbr_knowledge_sound`.
* `configured_path_error_le`, `prefixDegreeSchedule_joint`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Slots.Virtual

open scoped ENNReal NNReal Interactive.Choreo.ProtocolNotation
open Interactive Interaction OracleComp Sumcheck PFunctor FreeM
open Hosted (Step Secure NativePart NativeTermsAgree Final cubeSum prefixHead prefixPoint
  prefixHeadPoint prefixSum prefixHeadPolynomial prefixTailPolynomial pointOfChallenges
  nativeMaxDegree prefixDegreeSchedule prefixTailDegreeSchedule runRounds roundsSecure
  finalLanguage scheduledRbrError degreeLeftOf)
open Integer.Bridge (wordBits)
open VirtualOperands (ExitShape)
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

variable {domain : TraceDomain} {bundle : OracleBundle}

open private native_degree head_eq_bits perfect_of_uniform lane_error native_sum
  native_checked single_draw_error scheduled_cost from BinaryJoltQed.Piop.Router.Slots.Proofs.Gathers

/-- Every prefix round with the joint gather has degree two. -/
theorem prefixDegreeSchedule_joint (round : Fin wordBits) :
    Hosted.prefixDegreeSchedule slotsShape [jointShape] wordBits round = 2 := by
  unfold prefixDegreeSchedule
  rw [List.foldr_cons, List.foldr_nil, native_degree]
  split <;> simp [jointShape]

/-- The pending claim carried through the native rounds. -/
private def residual (logT : ℕ) (gathers : List (RoutedGather bundle)) (weights : Weights)
    (head : Fin wordBits → F128) (r : F128) (d : bundle.Data) : Prop :=
  r = gatherAlpha weights * MvPolynomial.eval head (jointPolynomial logT gathers d)

/-- The folds and the joint residual are checked downstream. -/
private def checkedPrefix (native : NativePart bundle slotsShape) (logT : ℕ)
    (gathers : List (RoutedGather bundle)) (exit : ExitShape) :
    Set (PrefixOutput exit × bundle.Data) :=
  {q | q.1.2.2.1 = native.values q.2 q.1.1 ∧
    residual logT gathers q.1.2.1 (prefixHead wordBits q.1.1) q.1.2.2.2.2.2 q.2}

/-- The honest prover also sends the native sum and the port fields at the same point. -/
private def honestPrefix (native : NativePart bundle slotsShape) (logT : ℕ)
    (gathers : List (RoutedGather bundle)) (exit : ExitShape) :
    Set (PrefixOutput exit × bundle.Data) :=
  {q | q ∈ checkedPrefix native logT gathers exit ∧
    q.1.2.2.2.1 = cubeSum (prefixTailPolynomial native [jointShape] wordBits q.1.2.1
      (prefixHead wordBits q.1.1) q.2) ∧
    q.1.2.2.2.2.1 = honestPortFields logT gathers exit (gatherAlpha q.1.2.1)
      (prefixHead wordBits q.1.1) q.2}

/-- The final native check retains both exit messages. -/
private def prefixReport (native : NativePart bundle slotsShape) (weights : Weights)
    (head : Fin wordBits → F128) (value r : F128) {exit : ExitShape}
    (port : Fin exit.fieldCount → F128) :
    Step bundle (Final bundle (nativeMaxDegree slotsShape)) (PrefixOutput exit) valuesSpec :=
  protocol
    input (finalClaim, (_, tailChallenges)), oracles data
    prover sends nativeValues : Fin slotsShape.valueCount → F128 :=
      native.values data (prefixPoint wordBits head
        (pointOfChallenges (slotsShape.rounds - wordBits) tailChallenges))
    verifier checks "StageClaimSumcheckFailed: native outputs" : finalClaim =
      ∑ claim : Fin slotsShape.claimCount, Hosted.nativeWeight weights claim *
        native.term (prefixPoint wordBits head
          (pointOfChallenges (slotsShape.rounds - wordBits) tailChallenges)) nativeValues claim
    output (prefixPoint wordBits head (pointOfChallenges (slotsShape.rounds - wordBits) tailChallenges),
      weights, nativeValues, value, port, r), oracles data

/-- With true folds the continued check evaluates the tail polynomial. -/
private theorem tailCheck (native : NativePart bundle slotsShape) (agree : NativeTermsAgree native)
    (members : Hosted.HostedMembers bundle [jointShape]) (weights : Weights) (head : Fin wordBits → F128)
    (tail : Fin (slotsShape.rounds - wordBits) → F128) (d : bundle.Data) :
    let point := prefixPoint (rounds := slotsShape.rounds) wordBits head tail
    MvPolynomial.eval tail (prefixTailPolynomial native [jointShape] wordBits weights head d) =
      ∑ i, Hosted.nativeWeight weights i * native.term point (native.values d point) i := by
  dsimp only
  rw [((prefixSum native members wordBits (by decide) weights d).2 head).2 tail]
  exact Finset.sum_congr rfl fun i _ => congrArg (_ * ·) (agree d _ i).symm

/-- The eleven native rounds and the fold report, with no charge for the report. -/
private def tailError :
    Errors (append (Hosted.prefixTailProtocolSpec slotsShape wordBits) fun _ => valuesSpec) :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (Hosted.prefixTailProtocolSpec slotsShape wordBits)
    (fun _ => valuesSpec)
    (scheduledRbrError (nativeMaxDegree slotsShape)
      (degreeLeftOf (prefixTailDegreeSchedule slotsShape wordBits)) (slotsShape.rounds - wordBits))
    fun _ _ => 0

/-- The continuation tests the native exit. Only completeness needs the honest port fields. -/
private theorem continuationSecure (native : NativePart bundle slotsShape)
    (agree : NativeTermsAgree native) (logT : ℕ) (gathers : List (RoutedGather bundle))
    (exit : ExitShape) (weights : Weights) (head : Fin wordBits → F128) (value r : F128)
    (port : Fin exit.fieldCount → F128) :
    let P := prefixTailPolynomial native [jointShape] wordBits weights head
    let R := residual logT gathers weights head r
    let script := fun t => (runRounds (O := bundle) (nativeMaxDegree slotsShape)
      (prefixTailDegreeSchedule slotsShape wordBits) P t).bind
        (prefixReport native weights head value r (exit := exit) port)
    Choreo.PerfectlyComplete script
      {q | (R q.1.2 ∧ value = cubeSum (P q.1.2) ∧
        port = honestPortFields logT gathers exit (gatherAlpha weights) head q.1.2) ∧
        q.1.1 = cubeSum (P q.1.2)}
      {q | q.1 ∈ honestPrefix native logT gathers exit} ∧
    (Choreo.oracleVerifier script).rbrSoundnessUsing
      {q | R q.2 ∧ q.1 = cubeSum (P q.2)} (checkedPrefix native logT gathers exit)
      ⟨Choreo.uniformDraw _⟩ tailError := by
  dsimp only
  let P := prefixTailPolynomial native [jointShape] wordBits weights head
  let R := residual logT gathers weights head r
  let schedule := prefixTailDegreeSchedule slotsShape wordBits
  let loop := runRounds (O := bundle) (nativeMaxDegree slotsShape) schedule P
  let report := prefixReport native weights head value r (exit := exit) port
  have rounds (A : bundle.Data → Prop) := roundsSecure (O := bundle) (bound := nativeMaxDegree slotsShape)
    True schedule P A (fun _ => Hosted.nativeMaxDegreePos slotsShape) (fun _ => le_rfl)
    (Hosted.prefixTailDegree native [jointShape] wordBits weights head)
  have fits : wordBits ≤ slotsShape.rounds := by decide
  constructor
  · let honest := fun d => R d ∧ value = cubeSum (P d) ∧
      port = honestPortFields logT gathers exit (gatherAlpha weights) head d
    have hreport : Choreo.PerfectlyComplete report
        {q | q.1 ∈ finalLanguage (O := bundle) (nativeMaxDegree slotsShape) P honest}
        {q | q.1 ∈ honestPrefix native logT gathers exit} := by
      rintro ⟨⟨t,x,ch⟩,d⟩ w ⟨⟨hr, he, hp⟩, ht⟩ obs hobs
      have hcheck := ht.trans (tailCheck native agree (jointMembers logT gathers) weights head
        (pointOfChallenges (slotsShape.rounds - wordBits) ch) d)
      dsimp only at hcheck
      simp only [report, prefixReport, Choreo.jointRun, Choreo.withInputOracles,
        Choreo.jointRunAux_send, Choreo.jointRunAux_finish, mem_support_bind_iff,
        Choreo.support_liftUnif, Choreo.support_simulateQ_liftChalMessage,
        mem_support_pure_iff] at hobs
      obtain ⟨_, rfl, _, rfl, rfl⟩ := hobs
      simp only [Choreo.VerifierComp.eval_monadBind, Choreo.VerifierComp.eval_check,
        Choreo.VerifierComp.eval_monadPure, OracleMap.weaken, Choreo.PrefixOf.map, OracleMap.comp,
        OracleMap.id, Function.comp_apply, hcheck, decide_true, List.append_nil,
        List.all_cons, List.all_nil, Bool.and_true, ite_true]
      refine ⟨trivial, ⟨rfl, ?_⟩, ?_, ?_⟩
      · dsimp only
        rw [prefixHeadPoint fits]
        exact hr
      · dsimp only
        rw [prefixHeadPoint fits]
        exact he
      · dsimp only
        rw [prefixHeadPoint fits]
        exact hp
    exact ((rounds honest).complete trivial).bind hreport
  · have hreport : (Choreo.oracleVerifier report).rbrSoundnessUsing
        (finalLanguage (O := bundle) (nativeMaxDegree slotsShape) P R)
        (checkedPrefix native logT gathers exit) ⟨Choreo.uniformDraw _⟩ (fun _ => 0) := by
      refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨⟨t,x,ch⟩,d⟩ hx =>
        .messageKeep fun values => .done fun _ hacc => hx ?_
      rw [Choreo.oracleVerifier_validAcceptance_iff] at hacc
      let tail := pointOfChallenges (slotsShape.rounds - wordBits) ch
      have hv : values = native.values d (prefixPoint wordBits head tail) := hacc.2.1
      have hr : residual logT gathers weights (prefixHead wordBits
          (prefixPoint (rounds := slotsShape.rounds) wordBits head tail)) r d := hacc.2.2
      rw [prefixHeadPoint fits] at hr
      subst values
      refine ⟨hr, Eq.trans ?_ (tailCheck native agree (jointMembers logT gathers) weights head tail d).symm⟩
      exact of_decide_eq_true (hacc.1 _ List.mem_cons_self)
    rw [Choreo.uniformDraw_append]
    exact Choreo.rbrSoundnessUsing_bind loop report (rounds R).sound hreport

/-- The recorded challenges and reduced claim at the end of the word-bit rounds. -/
private abbrev HeadResult (bundle : OracleBundle) :=
  Final bundle (Finset.univ.sup (prefixDegreeSchedule slotsShape [jointShape] wordBits))

/-- The native exit and port messages precede all eleven native draws. -/
private def atExit (native : NativePart bundle slotsShape) (logT : ℕ)
    (gathers : List (RoutedGather bundle)) (exit : ExitShape) (weights : Weights) :
    Step bundle (HeadResult bundle) (PrefixOutput exit)
      (append (exitMessagesSpec exit) fun _ =>
        append (Hosted.prefixTailProtocolSpec slotsShape wordBits) fun _ => valuesSpec) :=
  fun x =>
    let head := pointOfChallenges wordBits x.2.2
    let P := prefixTailPolynomial native [jointShape] wordBits weights head
    Choreo.send (P' := fun _ => Unit) F128
      (fun w d => pure ⟨cubeSum (P d), w⟩) fun value =>
    Choreo.send (P' := fun _ => Unit) (Fin exit.fieldCount → F128)
      (fun w d => pure ⟨honestPortFields logT gathers exit (gatherAlpha weights) head d, w⟩)
      fun port =>
        (runRounds (O := bundle) (nativeMaxDegree slotsShape)
          (prefixTailDegreeSchedule slotsShape wordBits) P value).bind
          (prefixReport native weights head value (x.1 - value) (exit := exit) port)

/-- Specialize soundness at one input while retaining the same output predicate. -/
private theorem checkedAt {X Y : Type} {p : OracleProtocolSpec} [Choreo.HasUniformChallenges p]
    {s : Step bundle X Y p} {input : Set (X × bundle.Data)} {output : Set (Y × bundle.Data)}
    {err : Errors p} (x : X) (d : bundle.Data)
    (sound : (Choreo.oracleVerifier s).rbrSoundnessUsing input output ⟨Choreo.uniformDraw p⟩ err)
    {state : Prop} (start : (x, d) ∈ input → state) :
    Checked (s x) d state (fun y data => (y, data) ∈ output) err :=
  Checked.of_sound sound start (fun _ h => h)

/-- The native exit and the joint residual reconstruct the sixth claim for every port message. -/
private theorem exitSecure (native : NativePart bundle slotsShape) (agree : NativeTermsAgree native)
    (logT : ℕ) (gathers : List (RoutedGather bundle)) (exit : ExitShape) (weights : Weights) :
    Secure True (atExit native logT gathers exit weights)
      (finalLanguage (O := bundle) (Finset.univ.sup (prefixDegreeSchedule slotsShape [jointShape] wordBits))
        (prefixHeadPolynomial native (jointMembers logT gathers) wordBits weights) (fun _ => True))
      (honestPrefix native logT gathers exit) (checkedPrefix native logT gathers exit)
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (exitMessagesSpec exit)
        (fun _ => append (Hosted.prefixTailProtocolSpec slotsShape wordBits) fun _ => valuesSpec)
        (fun _ => 0) fun _ => tailError) := by
  let head := fun x : HeadResult bundle => pointOfChallenges wordBits x.2.2
  let value := fun (x : HeadResult bundle) (d : bundle.Data) =>
    cubeSum (prefixTailPolynomial native [jointShape] wordBits weights (head x) d)
  have split (x : HeadResult bundle) (d : bundle.Data) :
      residual logT gathers weights (head x) (x.1 - value x d) d ↔ x.1 =
        MvPolynomial.eval (head x)
          (prefixHeadPolynomial native (jointMembers logT gathers) wordBits weights d) := by
    let _ : Unique (Fin [jointShape].length) := inferInstanceAs (Unique (Fin 1))
    unfold residual value
    rw [sub_eq_iff_eq_add', ((prefixSum native (jointMembers logT gathers) wordBits
      (by decide) weights d).2 (head x)).1, Fintype.sum_unique]
    have member : Hosted.prefixMemberPolynomial wordBits (jointMembers logT gathers jointIndex) d =
        jointPolynomial logT gathers d := by
      rw [Hosted.prefixMemberPolynomial, dite_eq_left
        (show ([jointShape].get jointIndex).windowLength = wordBits from rfl)]
      exact MvPolynomial.rename_id_apply _
    rw [← member]
    rfl
  constructor
  · rintro _ ⟨x,d⟩ w hx obs hobs
    simp only [Choreo.jointRun, atExit, Choreo.jointRunAux_send, Choreo.liftUnif_pure,
      mem_support_bind_iff, Choreo.support_simulateQ_liftChalMessage,
      mem_support_pure_iff] at hobs
    obtain ⟨_, rfl, _, ⟨_, rfl, run, hrun, rfl⟩, rfl⟩ := hobs
    let port := honestPortFields logT gathers exit (gatherAlpha weights) (head x) d
    exact (continuationSecure native agree logT gathers exit weights (head x)
      (value x d) (x.1 - value x d) port).1 (value x d, d) w
        ⟨⟨(split x d).mpr hx.2, rfl, rfl⟩, rfl⟩ run hrun
  · apply Checked.sound
    intro x d
    unfold atExit
    apply Checked.message
    intro v
    apply Checked.message
    intro port
    refine checkedAt v d (continuationSecure native agree logT gathers exit weights
      (head x) v (x.1 - v) port).2 ?_
    rintro ⟨hr, hv⟩
    change v = value x d at hv
    subst v
    exact ⟨trivial, (split x d).mp hr⟩

/-- A public check restricts completeness and cannot turn a rejection into acceptance. -/
private theorem secureCheck {X Y : Type} {p : OracleProtocolSpec} [Choreo.HasUniformChallenges p]
    {s : Step bundle X Y p} {input : Set (X × bundle.Data)}
    {honest checked : Set (Y × bundle.Data)} {err : Errors p} {ok : Prop}
    (name : String) (flag : Bool) (passes : ok → flag = true)
    (h : Secure ok s input honest checked err) :
    Secure ok (fun x => Choreo.check name flag (s x)) input honest checked err := by
  constructor
  · intro hok x w hx obs hobs
    apply h.complete hok x w hx obs
    simpa only [Choreo.jointRun, Choreo.jointRunAux_check, passes hok, Bool.and_true] using hobs
  · apply Checked.sound
    intro x d
    obtain ⟨tree⟩ := checkedAt x d h.sound id
    exact ⟨tree.weaken id fun _ ha =>
      ⟨fun chk hc => ha.1 chk (List.mem_cons_of_mem _ hc), ha.2⟩⟩

/-- Combine the two claims and reduce the joint head before resuming on the native claim. -/
private theorem prefixSecure (native : NativePart bundle slotsShape) (agree : NativeTermsAgree native)
    (logT : ℕ) (gathers : List (RoutedGather bundle)) (exit : ExitShape) :
    Secure True (prefixProtocol native logT gathers exit)
      (Hosted.hostInputLanguage native (jointMembers logT gathers))
      (honestPrefix native logT gathers exit) (checkedPrefix native logT gathers exit)
      (prefixRoundError exit) := by
  let members := jointMembers logT gathers
  have hs : Hosted.PrefixShape slotsShape [jointShape] wordBits :=
    ⟨by decide, by simp [jointShape], by decide, by decide⟩
  let schedule := prefixDegreeSchedule slotsShape [jointShape] wordBits
  let P := prefixHeadPolynomial native members wordBits
  have head (c : Hosted.Combined slotsShape [jointShape]) :=
    (roundsSecure (O := bundle) (bound := Finset.univ.sup schedule) True schedule (P c.2.1)
      (fun _ => True) (Hosted.prefixHeadDegreePos slotsShape [jointShape] wordBits)
      (fun j => Finset.le_sup (f := schedule) (Finset.mem_univ j))
      (Hosted.prefixHeadDegree native members wordBits hs c.2.1)).bind
      (exitSecure native agree logT gathers exit c.2.1)
  let s := fun (c : Hosted.Combined slotsShape [jointShape]) t =>
    (runRounds (O := bundle) (Finset.univ.sup schedule) schedule (P c.2.1) t).bind
      (atExit native logT gathers exit c.2.1)
  have rest := Secure.specialize (s := s)
    (input := Hosted.combined native members)
    (mid := fun c => {q | True ∧ q.1 = cubeSum (P c.2.1 q.2)})
    (fun c => c.1) (fun c d => by
      change (True ∧ c.1 = cubeSum (prefixHeadPolynomial native members wordBits c.2.1 d)) ↔
        c.1 = c.2.1 ⬝ᵥ Hosted.trueClaims native members d
      rw [true_and, Hosted.prefixTarget native members wordBits hs]) head
  have full := (Hosted.drawSecure True native members).bind
    (secureCheck "StageClaimSumcheckFailed: prefix-exit" (decide (Hosted.PrefixShape
      slotsShape [jointShape] wordBits)) (fun _ => decide_eq_true hs) rest)
  have script : prefixProtocol native logT gathers exit =
      fun claims => (Hosted.drawWeights (O := bundle) slotsShape [jointShape] claims).bind
        fun c => Choreo.check "StageClaimSumcheckFailed: prefix-exit"
          (decide (Hosted.PrefixShape slotsShape [jointShape] wordBits)) (s c c.1) := rfl
  rw [script]
  unfold prefixRoundError
  exact full

/-- With no gathers, the exit check precedes the native protocol and a return of its output. -/
private theorem nilSecure (routing : NativeRouting domain bundle) (exit : ExitShape)
    (sums : routing.SumsToClaim) (terminal : routing.FinalValueMatches) :
    Secure (exit.memory = false) (nilProtocol domain routing exit) (Slots.inputLanguage routing)
      (Slots.outputLanguage routing) (Slots.outputLanguage routing) nilRoundError := by
  let finish : Step bundle (Output domain) (Output domain) OracleProtocolSpec.done :=
    fun out => Choreo.done out (OracleMap.id bundle)
  have native : Secure (exit.memory = false) (nativeProtocol domain routing)
      (Slots.inputLanguage routing) (Slots.outputLanguage routing) (Slots.outputLanguage routing)
      routerSlotsRoundError := by
    constructor
    · exact fun _ => perfect_of_uniform (native_complete routing sums terminal _)
    · exact Checked.sound (native_checked routing sums terminal)
  have keep : Secure (exit.memory = false) finish (Slots.outputLanguage routing)
      (Slots.outputLanguage routing) (Slots.outputLanguage routing) (fun _ => 0) := by
    constructor
    · rintro _ ⟨out,d⟩ w h obs hobs
      simp only [Choreo.jointRun, finish, Choreo.done, Choreo.jointRunAux_finish,
        mem_support_pure_iff] at hobs
      subst obs
      exact ⟨rfl, h⟩
    · exact Checked.sound fun _ _ => ⟨.done fun hn ha => hn ha.2⟩
  exact secureCheck "ProofShape: port exit without gathers" (decide (exit.memory = false))
    (fun h => decide_eq_true h) (native.bind keep)

/-- Reading back the native and gather coefficients recovers the entire draw. -/
private theorem weights_eq (weights : Weights) :
    mixWeights (weights (Fin.castAdd [jointShape].length (0 : Fin 1))) (gatherAlpha weights) =
      weights := by
  funext i
  change Fin 2 at i
  fin_cases i <;> rfl

/-- The honest prefix gives all four output equations in the batch coordinates. -/
private theorem project_honest (routing : NativeRouting domain bundle)
    (gathers : List (RoutedGather bundle)) (exit : ExitShape) (input : Input domain)
    (c : Fin 2 → F128) (out : PrefixOutput exit) (d : bundle.Data)
    (truth : (out, d) ∈ honestPrefix (slotsNative routing input c) domain.logT gathers exit) :
    (virtualOutput input c gathers out, d) ∈ honestOutputLanguage routing gathers exit := by
  obtain ⟨⟨values, hr⟩, he, hp⟩ := truth
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩
  · intro router
    change out.2.2.1 (routerIndex router) = routing.foldValue d input.cyclePoint out.1 router
    change out.2.2.1 = nativeValues routing input d out.1 at values
    erw [values, nativeValues_def]
    cases router <;> rfl
  · erw [head_eq_bits] at hr
    exact hr
  · erw [head_eq_bits, ← weights_eq out.2.1] at he
    exact he
  · erw [head_eq_bits] at hp
    exact hp

/-- The two prefix claims assert the native sum and the joint registered sum. -/
private theorem prefixClaims_iff (routing : NativeRouting domain bundle)
    (gathers : List (RoutedGather bundle)) (input : Input domain) (c : Fin 2 → F128)
    (data : bundle.Data) :
    (prefixClaims input c gathers, data) ∈ Hosted.hostInputLanguage
        (slotsNative routing input c) (jointMembers domain.logT gathers) ↔
      slotClaim input c = cubeSum (nativePolynomial routing input c data) ∧
        RegisteredSum domain.logT gathers (jointValue gathers) data := by
  constructor
  · exact fun h => ⟨h.1 (0 : Fin 1), h.2 jointIndex⟩
  · rintro ⟨native, joint⟩
    constructor
    · intro i
      change Fin 1 at i
      fin_cases i
      exact native
    · intro i
      change Fin 1 at i
      fin_cases i
      exact joint

/-- **Completeness of the configured batch**, with error zero for every challenge oracle. For an
admitted exit, from a true input (the batch-1 claims are true and the registered target is the joint sum), the honest
prover makes the verifier accept. The folds are true, the residual is $\alpha$ times the joint
gather at $r_{\mathrm{bit}}$, the exit value is the native claim at $r_{\mathrm{bit}}$ and the port
fields are the honest routed sums. -/
theorem configured_complete (domain : TraceDomain) (bundle : OracleBundle)
    (routing : NativeRouting domain bundle) (exit : ExitShape)
    (gathers : List (RoutedGather bundle)) (sums : routing.SumsToClaim)
    (finalMatches : routing.FinalValueMatches) (admitted : exitAdmitted gathers exit = true)
    (oracle : StatefulOracle unifSpec
      (challengeSpec oracleRoles (configuredProtocolSpec exit gathers))) :
    (Choreo.oracleReduction (configuredProtocol domain routing exit gathers)).completeness
      oracle
      {claim | claim.1 ∈ configuredInputLanguage routing gathers}
      {claim | claim.1 ∈ configuredHonestOutputLanguage routing exit gathers} 0 := by
  cases gathers with
  | nil =>
    have h : exit.memory = false := by simpa [exitAdmitted] using admitted
    exact ((nilSecure routing exit sums finalMatches).complete h).completeness oracle
  | cons g gs =>
    apply Choreo.oracleReduction_completeness_of_jointRun
    rintro ⟨input, data⟩ ⟨⟩ truth obs hobs
    simp only [Choreo.jointRun, configuredProtocol, batchProtocol, Choreo.jointRunAux,
      mem_support_bind_iff, Choreo.support_simulateQ_liftChalChallenge, mem_support_pure_iff] at hobs
    obtain ⟨c, _, o, ho, rfl⟩ := hobs
    have hi : (prefixClaims input c (g :: gs), data) ∈ Hosted.hostInputLanguage
        (slotsNative routing input c) (jointMembers domain.logT (g :: gs)) := by
      exact (prefixClaims_iff routing _ input c data).mpr
        ⟨slotsNative_sums_to_claim domain bundle routing sums finalMatches input data c truth.1,
          truth.2⟩
    have complete := (prefixSecure _ (slotsNative_terms_agree domain bundle routing finalMatches
      input c) domain.logT (g :: gs) exit).complete trivial
    obtain ⟨mid, hmid, tail, htail, heq⟩ := Choreo.support_jointRunAux_bindPath _ _ _ _ _ o ho
    have hm := complete (prefixClaims input c (g :: gs), data) () hi mid hmid
    rw [hm.1] at htail
    simp only [Choreo.jointRunAux, mem_support_pure_iff] at htail
    subst tail
    dsimp only
    rw [heq]
    exact ⟨rfl, project_honest routing (g :: gs) exit input c _ _ hm.2⟩

/-- **An inadmissible exit is rejected.** With no gather and a memory target, a check fails on
every transcript.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
theorem configured_rejects (domain : TraceDomain) (bundle : OracleBundle)
    (routing : NativeRouting domain bundle) (exit : ExitShape)
    (gathers : List (RoutedGather bundle)) (bad : exitAdmitted gathers exit = false) :
    ∀ input d tr, ((configuredProtocol domain routing exit gathers input).eval d tr).1.all
      Choreo.VerifierCheck.holds = false := by
  cases gathers with
  | cons => simp [exitAdmitted] at bad
  | nil =>
    have h : exit.memory = true := by simpa [exitAdmitted] using bad
    intro input d tr
    simp only [configuredProtocol, nilProtocol, Choreo.eval_check, List.all_cons,
      h, Bool.true_eq_false, decide_false, Bool.false_and]

/-- A wrong joint sum survives no lane draw. A wrong lane triple costs at most $1/q$. -/
private theorem lanes_with_gathers (routing : NativeRouting domain bundle)
    (sums : routing.SumsToClaim) (terminal : routing.FinalValueMatches)
    (gathers : List (RoutedGather bundle)) (input : Input domain)
    (data : bundle.Data) (wrong : (input, data) ∉ inputLanguage routing gathers) :
    Pr{let c ← $ᵗ (Fin 2 → F128)}[(prefixClaims input c gathers, data) ∈
      Hosted.hostInputLanguage (slotsNative routing input c) (jointMembers domain.logT gathers)] ≤
      (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  by_cases lanes : (input, data) ∈ Slots.inputLanguage routing
  · exact (prEvent_eq_zero_of_forall_not _ _ fun c h =>
      wrong ⟨lanes, ((prefixClaims_iff routing gathers input c data).mp h).2⟩).trans_le bot_le
  refine (prEvent_mono _ _ _ fun c h => ?_).trans (lane_error routing input data lanes)
  exact ((prefixClaims_iff routing gathers input c data).mp h).1.trans
    (native_sum routing sums terminal input data c)

/-- True router folds determine all five native values, and the bit point fixes the residual. -/
private theorem prefix_of_output (routing : NativeRouting domain bundle)
    (gathers : List (RoutedGather bundle)) (exit : ExitShape)
    (input : Input domain) (c : Fin 2 → F128) (out : PrefixOutput exit) (d : bundle.Data)
    (truth : (virtualOutput input c gathers out, d) ∈ outputLanguage routing gathers exit) :
    (out, d) ∈ checkedPrefix (slotsNative routing input c) domain.logT gathers exit := by
  constructor
  · funext i
    change Fin 5 at i
    have hi : routerIndex (routerAt i) = i := by fin_cases i <;> rfl
    have fold := truth.1 (routerAt i)
    change out.2.2.1 (routerIndex (routerAt i)) =
      routing.foldValue d input.cyclePoint out.1 (routerAt i) at fold
    rw [hi] at fold
    exact fold.trans (nativeValues_def routing input d out.1 i).symm
  · erw [head_eq_bits]
    exact truth.2

/-- **Round-by-round soundness of the configured batch** with uniform challenges and the errors
`configuredRoundError`: $1/q$ for the lane coefficients, $1/q$ for $(a_0, \alpha)$, $2/q$ for each
of the six word-bit rounds and each of the eleven native rounds. The port fields carry no claim
that this batch checks. The statement covers every exit, including an inadmissible one, which
`configured_rejects` rejects. -/
theorem configured_rbr_sound (domain : TraceDomain) (bundle : OracleBundle)
    (routing : NativeRouting domain bundle) (exit : ExitShape)
    (gathers : List (RoutedGather bundle)) (sums : routing.SumsToClaim)
    (finalMatches : routing.FinalValueMatches) :
    (Choreo.oracleVerifier (configuredProtocol domain routing exit gathers)).rbrSoundness
      (configuredInputLanguage routing gathers)
      (configuredOutputLanguage routing exit gathers)
      (configuredRoundError exit gathers) := by
  cases gathers with
  | nil => exact (nilSecure routing exit sums finalMatches).sound
  | cons g gs =>
    change (Choreo.oracleVerifier (batchProtocol domain routing (g :: gs) exit)).rbrSoundness
      (inputLanguage routing (g :: gs)) (outputLanguage routing (g :: gs) exit)
      (batchRoundError exit)
    apply Checked.sound
    intro input d
    unfold batchProtocol
    apply Checked.draw (fun c => (prefixClaims input c (g :: gs), d) ∈
      Hosted.hostInputLanguage (slotsNative routing input c) (jointMembers domain.logT (g :: gs)))
      (lanes_with_gathers routing sums finalMatches (g :: gs) input d)
    intro c
    have sound := (prefixSecure _ (slotsNative_terms_agree domain bundle routing finalMatches
      input c) domain.logT (g :: gs) exit).sound
    have first := checkedAt (prefixClaims input c (g :: gs)) d sound id
    refine Checked.bind (q := OracleProtocolSpec.done) first ?_
    exact fun out data => ⟨.done fun hn ha =>
      hn (prefix_of_output routing (g :: gs) exit input c out data ha.2)⟩

/-- **Round-by-round knowledge soundness of the configured batch**, with the challenges and
errors of `configured_rbr_sound` and an empty auxiliary witness. -/
theorem configured_rbr_knowledge_sound (domain : TraceDomain) (bundle : OracleBundle)
    (routing : NativeRouting domain bundle) (exit : ExitShape)
    (gathers : List (RoutedGather bundle)) (sums : routing.SumsToClaim)
    (finalMatches : routing.FinalValueMatches) :
    (Choreo.oracleVerifier
      (configuredProtocol domain routing exit gathers)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ configuredInputLanguage routing gathers)
      (fun _ _ output (_ : Unit) => output ∈ configuredOutputLanguage routing exit gathers)
      (configuredRoundError exit gathers) := by
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (configured_rbr_sound domain bundle routing exit gathers sums finalMatches)

/-- The exit messages and folds add no challenges between the two quadratic loops. -/
private theorem prefix_cost (exit : ExitShape) (path : Path (prefixProtocolSpec exit)) :
    ∑ c ∈ challengeNodesOn oracleRoles (prefixProtocolSpec exit) path, prefixRoundError exit c ≤
        (Fintype.card F128 : ℝ≥0∞)⁻¹ +
          ((wordBits : ℝ≥0∞) * (((2 : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞) +
          ((slotsShape.rounds - wordBits : ℕ) : ℝ≥0∞) *
            (((2 : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞)) := by
  let parts := append (Batching.combineClaimsProtocolSpec Weights) fun _ =>
    append (Hosted.prefixHeadProtocolSpec slotsShape [jointShape] wordBits) fun _ =>
      append (exitMessagesSpec exit) fun _ =>
        append (Hosted.prefixTailProtocolSpec slotsShape wordBits) fun _ => valuesSpec
  change ∑ c ∈ challengeNodesOn oracleRoles parts path, prefixRoundError exit c ≤ _
  simp only [parts, prefixRoundError, sum_challengeNodesOn_combineDraw,
    Finset.sum_const_zero, add_zero, zero_add]
  exact add_le_add (single_draw_error _ _).le
    (add_le_add (scheduled_cost _ _ _ prefixDegreeSchedule_joint _)
      (scheduled_cost _ _ (prefixTailDegreeSchedule slotsShape wordBits)
        (fun _ => native_degree) _))

/-- **The ledger's error for the configured batch.** Along any path the errors sum to at most
$(1 + 1 + 6 \cdot 2 + 11 \cdot 2)/2^{128} = 36/2^{128}$, for every gather list and exit shape. -/
theorem configured_path_error_le {bundle : OracleBundle} (exit : ExitShape)
    (gathers : List (RoutedGather bundle))
    (path : PFunctor.FreeM.Path (configuredProtocolSpec exit gathers)) :
    ∑ node ∈ challengeNodesOn oracleRoles (configuredProtocolSpec exit gathers) path,
        configuredRoundError exit gathers node
      ≤ 36 / (2 : ℝ≥0∞) ^ 128 := by
  cases gathers with
  | nil =>
    change ∑ node ∈ challengeNodesOn oracleRoles nilProtocolSpec path, nilRoundError node ≤ _
    simp only [nilRoundError, sum_challengeNodesOn_combineDraw, Finset.sum_const_zero, add_zero]
    exact Slots.configured_path_error_le [] (by simp [GatherShape]) _
  | cons _ _ =>
    change ∑ node ∈ challengeNodesOn oracleRoles (batchProtocolSpecParts exit) path,
      batchRoundError exit node ≤ _
    simp only [batchRoundError, sum_challengeNodesOn_combineDraw, Finset.sum_const_zero, add_zero]
    refine (add_le_add (single_draw_error _ _).le (prefix_cost exit _)).trans_eq ?_
    have card : Fintype.card F128 = 2 ^ 128 := field_card_eq_two_pow_128
    simp only [ENNReal.coe_div (by simp : (Fintype.card F128 : ℝ≥0) ≠ 0), ENNReal.coe_natCast]
    rw [card, show slotsShape.rounds - wordBits = 11 by decide]
    unfold wordBits
    push_cast
    simp only [div_eq_mul_inv]
    ring_nf

end BinaryJoltQed.Piop.Router.Slots.Virtual
