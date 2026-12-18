import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Outer

/-!
# Input sums of the outer batch

The outer batch checks the native lane equations and each hosted target on the
same sheets. The sparse members keep their original indices, including when
two targets coincide. The optional auxiliary member comes last.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction Hosted Protocol Verifier.Transcript Router.Slots
open Integer.Bridge Memory.Bytecode.HostComposition Ledger
open private Tau Configured.factors host_last from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Outer

variable {dom : TraceDomain} {o : MachineOracles dom} (tables : MachineTables o)
  (load : Bool) (d : o.bundle.Data) {ss : List MemberShape} {s : Spec.Shape}
  (members ms : HostedMembers o.bundle ss) (targets : Fin ss.length → F128)
  (same : ∀ i, (ms i).expectedFinalClaim = (members i).expectedFinalClaim)
  (terms : ∀ tau, MemberTermsAgree (outerNative tables load tau) ms)
  (off : ∀ i, (ss.get i).defers = false)
  (time : dom.logT = s.logT)
  (deg : List.ofFn (degreeSchedule (outerShape dom.logT) ss) =
    hostedDegrees (6 + s.logT) 3 ((ScheduleInputs.ofShape s).hosted .spartanOuter))
  (rest : HostOutput (outerShape dom.logT) ss → Batches o.bundle) (P : Prop)
  (tail : ∀ out, (rest out).Proves s d
    ((slotInput (domain := dom) (shapes := ss) out, d) ∈
      inputLanguage (NativeRouting.configured tables load) ∧
      (∀ i, out.2.2.2.1 i = (ms i).outputs d (tailPoint (ss.get i).windowLength out.1)) ∧ P))

include same terms off time deg tail

set_option maxHeartbeats 600000 in
/-- At the configured round prices, the slot and member reports establish the lanes,
each interpreted member's Boolean cube sum and the suffix predicate. The native zero
claim precedes the hosted targets in the batching vector.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream`
`crates/binary-jolt-verifier/src/stages/hosted.rs::in_member_order` -/
theorem proves_outer_sums :
    (outer tables load members targets rest).Proves s d
      (Lanes tables load d ∧ (∀ i, targets i = cubeSum ((ms i).summand d)) ∧ P) := by
  have lanes := proves_outer tables load d members ms targets same terms off time deg rest P tail
  let sums := ∀ i, targets i = cubeSum ((ms i).summand d)
  refine (lanes.and (Q := sums) ?_).mono fun h => ⟨h.1.1, h.2, h.1.2⟩
  let sh := outerShape dom.logT
  let q := hostProtocolSpec sh ss
  let claims : Fin (sh.claimCount + ss.length) → F128 := Fin.append ![0] targets
  let script := Choreo.challenge (Fin (6 + dom.logT) → F128) fun tau =>
    hostProtocol (outerNative tables load tau) members claims
  refine Batches.proves_step (M := fun tr =>
    let y := (script.eval d tr).2
    (y.1, y.2) ∈ hostOutputLanguage (outerNative tables load tr.1) ms) ?_ ?_
  · refine Batches.changeSampler (u := @Choreo.HasUniformChallenges.append (Tau dom.logT)
      (fun _ => q) inferInstance (fun _ => inferInstance))
      (e := errors (p := Tau dom.logT) (q := q) (fun _ => nodeError (6 + dom.logT))
        (hostRbrError sh ss)) ?_ ?_
    · have start : SoundAt (p := Tau dom.logT) (fun _ => nodeError (6 + dom.logT))
          sums (fun _ => sums) := .direct fun _ => id
      refine start.append ?_
      rintro ⟨tau, ⟨⟩⟩
      let part := outerNative tables load tau
      have secure := host_round_by_round_sound part ms ⟨outer_terms _ _ _, terms tau⟩
      refine (soundAt_of_verifier secure claims d).mono ?_ ?_
      · intro ok i
        exact (Fin.append_right (![0] : Fin 1 → F128) targets i).symm.trans (ok.2 i)
      · intro tr ok
        unfold Valid
        rw [PhysicalSparse.host_eval_eq part ms members same claims d tr]
        exact ok
    · rintro ⟨_ | ⟨⟨⟩, n⟩, h⟩
      · change nodeError (6 + dom.logT) ≤ price s .spartanOuter 2 0
        rw [outer_tau_price, time]
      · exact (outer_host_price deg ⟨n, h⟩).le
  · rintro ⟨tau, t⟩
    dsimp only [script, Choreo.eval]
    rw [Reduce.Cycles.host_data]
    refine (tail _).mono ?_
    rintro ⟨valid, reports, _⟩
    refine ⟨Configured.factors tables load d tau _ valid, reports, ?_⟩
    have absent : deferredMember ss = .none := by
      simp [deferredMember]
      exact off
    rw [absent]
    exact host_last _ _ _ _ _ absent

/-- Dropping the indexed sums gives the original `Configured.proves_outer` conclusion. -/
theorem OuterSums.proves_outer :
    (outer tables load members targets rest).Proves s d (Lanes tables load d ∧ P) :=
  (proves_outer_sums tables load d members ms targets same terms off time deg rest P tail).mono
    fun h => ⟨h.1, h.2.2⟩

end BinaryJoltQed.Piop.Composition.Configured
