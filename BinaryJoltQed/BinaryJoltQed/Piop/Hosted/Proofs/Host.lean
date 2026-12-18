import BinaryJoltQed.Piop.Hosted.Proofs.Batch

/-!
# Terminal checks and security of the host

The host rejects multiple deferrals and, with one deferral, reports the unchecked term as the
residual of the final claim.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Hosted

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction OracleComp Verifier.Transcript

variable {O : OracleBundle} {shape : NativeShape} {shapes : List MemberShape}

/-- With at most one deferral, the omitted sum is exactly the optional residual. -/
private theorem deferralIff (hCount : deferralCount shapes ≤ 1)
    (term : Fin shapes.length → F128) (expected claim : F128) :
    claim = expected + ∑ i, (if (shapes.get i).defers then term i else 0) ↔
      ((deferredMember shapes).isSome ∨ claim = expected) ∧
        (deferredMember shapes).map (fun _ => claim - expected) =
          (deferredMember shapes).map term := by
  let p := fun i : Fin shapes.length => (shapes.get i).defers
  let indices := (List.finRange shapes.length).filter p
  have hLen : indices.length ≤ 1 := by
    have hMap := congrArg (List.filter MemberShape.defers) (List.map_get_finRange shapes)
    rw [List.filter_map] at hMap
    have h := congrArg List.length hMap
    rw [List.length_map] at h
    exact h.trans_le hCount
  cases h : deferredMember shapes with
  | none =>
    have no (i : Fin shapes.length) : ¬ (shapes.get i).defers = true :=
      fun hi => by
        have hs : (deferredMember shapes).isSome :=
          List.find?_isSome.mpr ⟨i, List.mem_finRange _, hi⟩
        simp [h] at hs
    simp only [ite_eq_right (no _), Finset.sum_const_zero, add_zero]
    simp
  | some i =>
    have hi : (shapes.get i).defers = true := List.find?_some (p := p) h
    have mem (j : Fin shapes.length) (hj : (shapes.get j).defers = true) : j ∈ indices :=
      List.mem_filter.mpr ⟨List.mem_finRange _, hj⟩
    have only (j : Fin shapes.length) (hj : (shapes.get j).defers = true) : j = i := by
      have hi' := mem i hi
      have hj' := mem j hj
      generalize indices = l at hi' hj' hLen
      match l with
      | [] => contradiction
      | [a] => exact (List.mem_singleton.mp hj').trans (List.mem_singleton.mp hi').symm
      | _ :: _ :: _ => simp at hLen
    rw [Finset.sum_eq_single i]
    · simp only [hi, ite_true, Option.isSome_some, true_or, true_and, Option.map_some,
        Option.some.injEq, sub_eq_iff_eq_add]
      rw [add_comm expected]
    · exact fun j _ hji => ite_eq_right (fun hj => hji (only j hj))
    · simp

/-- On true reports, passing the terminal check with a true residual tests the final claim. -/
private theorem hostCheckIff (native : NativePart O shape) (members : HostedMembers O shapes)
    (agree : TermsAgree native members) (hCount : deferralCount shapes ≤ 1)
    (weights : Weights shape shapes) (data : O.Data)
    (point : Fin (hostRounds shape shapes) → F128) (claim : F128) :
    let values := native.values data (tailPoint shape.rounds point)
    let outputs := honestMemberOutputs shape members data point
    let expected := expectedFinalValue native members weights point values outputs
    claim = MvPolynomial.eval point (hostPolynomial native members weights data) ↔
      ((deferredMember shapes).isSome ∨ claim = expected) ∧
      ((point, weights, values, outputs, (deferredMember shapes).map fun _ => claim - expected),
        data) ∈ hostOutputLanguage native members := by
  dsimp only
  rw [← hostTerminalValue native members agree weights data point, deferralIff hCount]
  exact and_congr_right fun _ => ⟨fun h => ⟨rfl, fun _ => rfl, h⟩, fun h => h.2.2⟩

/-- The two reports and two checks after the scheduled rounds. -/
private def hostReports (native : NativePart O shape) (members : HostedMembers O shapes)
    (weights : Weights shape shapes) :
    Step O (Final O (hostDegreeBound shape shapes)) (HostOutput shape shapes)
      (hostTerminalProtocolSpec shape shapes) :=
  protocol
    input (finalClaim, (_, challenges)), oracles data
    prover sends nativeValues : Fin shape.valueCount → F128 :=
      native.values data
        (tailPoint shape.rounds (pointOfChallenges (hostRounds shape shapes) challenges))
    prover sends memberOutputs :
        (member : Fin shapes.length) → Fin (shapes.get member).outputCount → F128 :=
      honestMemberOutputs shape members data
        (pointOfChallenges (hostRounds shape shapes) challenges)
    verifier checks "at most one deferral" : deferralCount shapes ≤ 1
    verifier checks "hosted terminal" : (deferredMember shapes).isSome ∨
      finalClaim = expectedFinalValue native members weights
        (pointOfChallenges (hostRounds shape shapes) challenges) nativeValues memberOutputs
    output (pointOfChallenges (hostRounds shape shapes) challenges, weights, nativeValues,
        memberOutputs, (deferredMember shapes).map fun _ => finalClaim - expectedFinalValue native
          members weights (pointOfChallenges (hostRounds shape shapes) challenges) nativeValues
          memberOutputs), oracles data

/-- Honest reports establish the output language, and any true reports force the final claim. -/
private theorem hostReportsSecure (native : NativePart O shape) (members : HostedMembers O shapes)
    (agree : TermsAgree native members) (weights : Weights shape shapes) :
    Secure (deferralCount shapes ≤ 1) (hostReports native members weights)
      (finalLanguage (O := O) (hostDegreeBound shape shapes)
        (hostPolynomial native members weights) (fun _ => True))
      (hostOutputLanguage native members) (hostOutputLanguage native members) (fun _ => 0) := by
  constructor
  · rintro hCount ⟨⟨t, x, challenges⟩, d⟩ w ⟨_, ht⟩ obs hobs
    obtain ⟨hcheck, hout⟩ := (hostCheckIff native members agree hCount weights d _ t).mp ht
    simp only [Choreo.jointRun, hostReports, Choreo.withInputOracles, Choreo.jointRunAux_send,
      Choreo.jointRunAux_finish, mem_support_bind_iff, Choreo.support_liftUnif,
      Choreo.support_simulateQ_liftChalMessage, mem_support_pure_iff] at hobs
    obtain ⟨_, rfl, _, ⟨_, rfl, _, rfl, rfl⟩, rfl⟩ := hobs
    refine ⟨?_, hout⟩
    simp only [Choreo.VerifierComp.eval_monadBind, Choreo.VerifierComp.eval_check,
      Choreo.VerifierComp.eval_monadPure, OracleMap.weaken, Choreo.PrefixOf.map, OracleMap.comp,
      OracleMap.id, Function.comp_apply, hCount, hcheck, decide_true, List.append_nil,
      List.cons_append, List.nil_append, List.all_cons, List.all_nil, Bool.and_true, ite_true]
  · refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨⟨t,x,ch⟩,d⟩ hx =>
      .messageKeep fun values => .messageKeep fun outputs => .done fun _ hacc => hx ?_
    rw [Choreo.oracleVerifier_validAcceptance_iff] at hacc
    have hCount : deferralCount shapes ≤ 1 :=
      of_decide_eq_true (hacc.1 _ List.mem_cons_self)
    have hv : values = native.values d (tailPoint shape.rounds
        (pointOfChallenges (hostRounds shape shapes) ch)) := hacc.2.1
    have ho : outputs = honestMemberOutputs shape members d
        (pointOfChallenges (hostRounds shape shapes) ch) := funext hacc.2.2.1
    subst values outputs
    refine ⟨trivial, (hostCheckIff native members agree hCount weights d _ t).mpr ⟨?_, hacc.2⟩⟩
    exact of_decide_eq_true (hacc.1 _ (List.mem_cons_of_mem _ List.mem_cons_self))

/-- The weighted sum, scheduled rounds and reports form the original host script. -/
theorem hostSecure (native : NativePart O shape) (members : HostedMembers O shapes)
    (agree : TermsAgree native members) :
    Secure (deferralCount shapes ≤ 1) (hostProtocol native members)
      (hostInputLanguage native members) (hostOutputLanguage native members)
      (hostOutputLanguage native members) (hostRbrError shape shapes) := by
  let ok := deferralCount shapes ≤ 1
  let P := hostPolynomial native members
  let s := fun c : Combined shape shapes =>
    fun t : F128 => (runRounds (O := O) (hostDegreeBound shape shapes)
      (degreeSchedule shape shapes) (P c.2.1) t).bind (hostReports native members c.2.1)
  have tail (c : Combined shape shapes) :=
    (roundsSecure (O := O) (bound := hostDegreeBound shape shapes) ok
      (degreeSchedule shape shapes) (P c.2.1) (fun _ => True)
      (hostDegreePos shape shapes) (fun j => Finset.le_sup (f := degreeSchedule shape shapes)
        (Finset.mem_univ j)) (fun d j => (hostDegree native members j).2.2 c.2.1 d)).bind
      (hostReportsSecure native members agree c.2.1)
  have rest := Secure.specialize (s := s) (input := combined native members)
    (mid := fun c => {q | True ∧ q.1 = cubeSum (P c.2.1 q.2)})
    (fun c => c.1) (fun c d => by
      change (True ∧ c.1 = cubeSum (hostPolynomial native members c.2.1 d)) ↔
        c.1 = c.2.1 ⬝ᵥ trueClaims native members d
      rw [true_and, hostTarget]) tail
  exact (drawSecure ok native members).bind rest

/-- Two deferrals fail the first terminal check regardless of the preceding rounds. -/
theorem rejectDeferrals : HostAtMostOneDeferral := by
  intro O shape shapes native members many claims data tr
  let rounds := fun c : Combined shape shapes =>
    runRounds (O := O) (hostDegreeBound shape shapes) (degreeSchedule shape shapes)
      (hostPolynomial native members c.2.1) c.1
  refine rejectsBind (s := drawWeights (O := O) shape shapes)
    (t := fun c => (rounds c).bind (hostReports native members c.2.1)) ?_ claims data tr
  intro c
  refine rejectsBind (s := fun _ : Unit => rounds c)
    (t := hostReports native members c.2.1) ?_ ()
  rintro ⟨t,x,ch⟩ d ⟨values, outputs, _⟩
  have bad : ¬ deferralCount shapes ≤ 1 := by omega
  change (decide (deferralCount shapes ≤ 1) && _) = false
  rw [decide_eq_false bad, Bool.false_and]

end BinaryJoltQed.Piop.Hosted
