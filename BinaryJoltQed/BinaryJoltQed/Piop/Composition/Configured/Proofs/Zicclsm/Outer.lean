import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Sparse.Eval
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.OuterPrice
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Outer
import BinaryJoltQed.Piop.Memory.Read.Proofs.DrawBounds

/-!
# The outer lane check from the slot claims

At the equality challenge the native sum is the multilinear evaluation of the packed
lane residuals. The slot protocol certifies its three factors. The sparse members can
use physical columns in their summands since their terminal functions are unchanged.
-/

noncomputable section
namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction PFunctor Hosted Verifier.Transcript Protocol Router.Slots
open Integer.Bridge
open Memory.Bytecode.HostComposition Ledger OracleComp
open scoped ENNReal
open private eval_vertex from BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Host

variable {dom : TraceDomain} {o : MachineOracles dom} (tables : MachineTables o)
  (load : Bool) (d : o.bundle.Data) {ss : List MemberShape} {s : Spec.Shape}

def Lanes := ∀ i j, Tables.laneResidual Encoding.theta (tables.witness load d) i j = 0

private def laneTable : Fin (2 ^ (6 + dom.logT)) → F128 :=
  SpartanOuter.rowCycleCube (logT := dom.logT)
    (Tables.laneResidual Encoding.theta (tables.witness load d)) ∘ finFunctionFinEquiv.symm

private theorem lanes_zero (h : ∀ i, laneTable tables load d i = 0) : Lanes tables load d := by
  intro i j
  let x := (finFunctionFinEquiv.symm i : Fin 6 → Fin 2)
  let y := (finFunctionFinEquiv.symm j : Fin dom.logT → Fin 2)
  have eq := h (finFunctionFinEquiv (Fin.append x y))
  have lo : BooleanTable.low (Fin.append x y) = x := funext fun k => Fin.append_left _ _ _
  have hi : BooleanTable.high (Fin.append x y) = y := funext fun k => Fin.append_right _ _ _
  simpa only [laneTable, Function.comp_apply, Equiv.symm_apply_apply, SpartanOuter.rowCycleCube,
    lo, hi, BooleanTable.index, x, y, Equiv.apply_symm_apply] using eq

private theorem lane_sum (tau : Fin (6 + dom.logT) → F128) :
    cubeSum ((outerNative tables load tau).summand 0 d) =
      EvalContext.mleAt tau (laneTable tables load d) := by
  have cubic : ∀ i, (outerPolynomial tables load tau d).degreeOf i ≤ 3 := by
    intro i
    unfold outerPolynomial
    refine (MvPolynomial.degreeOf_mul_le i _ _).trans (Nat.add_le_add
      (MvPolynomial.MLE_degreeOf _ i) (show _ ≤ 2 from ?_))
    refine (MvPolynomial.degreeOf_add_le i _ _).trans (max_le ?_ ?_)
    · exact (MvPolynomial.degreeOf_mul_le i _ _).trans
        (Nat.add_le_add (MvPolynomial.MLE_degreeOf _ i) (MvPolynomial.MLE_degreeOf _ i))
    · exact (MvPolynomial.MLE_degreeOf _ i).trans (by decide)
  change cubeSum (boundedPolynomial 3 (outerPolynomial tables load tau d)) = _
  rw [boundedPolynomial, ite_eq_left cubic, cubeSum, EvalContext.mleAt,
    ← finFunctionFinEquiv.sum_comp]
  refine Finset.sum_congr rfl fun vertex _ => ?_
  have value (factor : Fin 64 → Fin (2 ^ dom.logT) → F128) :
      MvPolynomial.eval ((![0, 1] : Fin 2 → F128) ∘ vertex)
        (MvPolynomial.MLE' ((SpartanOuter.rowCycleCube (logT := dom.logT) factor) ∘
          finFunctionFinEquiv.symm)) =
        SpartanOuter.rowCycleCube (logT := dom.logT) factor vertex := by
    exact (eval_vertex vertex ((SpartanOuter.rowCycleCube (logT := dom.logT) factor) ∘
      finFunctionFinEquiv.symm)).trans (by rw [Function.comp_apply, Equiv.symm_apply_apply])
  simp only [outerPolynomial, map_mul, map_add, value, laneTable, Function.comp_apply,
    Equiv.symm_apply_apply]
  exact congrArg (· * _) (eval_vertex vertex (fun idx => Protocol.eq tau (Protocol.bits idx)))

private abbrev Tau (t : ℕ) :=
  OracleProtocolSpec.challenge (Fin (6 + t) → F128) OracleProtocolSpec.done

private theorem first_draw :
    SoundAt (p := Tau dom.logT) (fun _ => nodeError (6 + dom.logT)) (Lanes tables load d)
      (fun tr => EvalContext.mleAt tr.1 (laneTable tables load d) = 0) := by
  refine RBRSoundnessTree.toRbrSoundnessUsing _ _ _ _ _ fun _ hn =>
    .oracleChallenge (fun tau => EvalContext.mleAt tau (laneTable tables load d) = 0)
      (fun _ => ?_) fun _ => .done fun h => h
  exact Memory.Read.prob_mle_zero _ (fun h => hn (lanes_zero tables load d h))

variable {B : OracleBundle} {shape : NativeShape}

private theorem host_last (native : NativePart B shape) (ms : HostedMembers B ss)
    (claims : Fin (shape.claimCount + ss.length) → F128)
    (data : B.Data) (tr : OracleTranscript (hostProtocolSpec shape ss))
    (none : deferredMember ss = .none) :
    ((hostProtocol native ms claims).eval data tr).2.1.2.2.2.2 = .none := by
  let batch := Batching.combineClaimsProtocolSpec (Fin (shape.claimCount + ss.length) → F128)
  let rounds := hostRoundsProtocolSpec shape ss
  let terminal := hostTerminalProtocolSpec shape ss
  let rest := FreeM.append rounds fun _ => terminal
  rw [← Generic.Transcript.append_split batch (fun _ => rest) tr]
  generalize Generic.Transcript.split _ _ tr = parts
  rcases parts with ⟨⟨w, ⟨⟩⟩, restTr⟩
  rw [← Generic.Transcript.append_split rounds (fun _ => terminal) restTr]
  generalize Generic.Transcript.split _ _ restTr = parts
  rcases parts with ⟨body, values, outputs, ⟨⟩⟩
  unfold hostProtocol
  erw [Choreo.eval_bind, Batching.eval_combineClaims]
  dsimp only
  erw [Choreo.eval_bind]
  simp only [none, Option.map_none]
  split
  rfl

private theorem factors (tau : Fin (6 + dom.logT) → F128)
    (y : HostOutput (outerShape dom.logT) ss)
    (ok : (slotInput (domain := dom) (shapes := ss) y, d) ∈
      inputLanguage (NativeRouting.configured tables load)) :
    y.2.2.1 = (outerNative tables load tau).values d (tailPoint (6 + dom.logT) y.1) := by
  let point := tailPoint (6 + dom.logT) y.1
  let input := slotInput (domain := dom) (shapes := ss) y
  have fixed : input.outerPoint = ⟨List.ofFn point, by simp [point]⟩ := by
    apply Subtype.ext
    change List.ofFn (fun i : Fin 6 => point (Fin.castAdd dom.logT i)) ++
      List.ofFn (fun i => point (Fin.natAdd 6 i)) = _
    rw [← List.ofFn_fin_append, Fin.append_castAdd_natAdd]
  change (y.2.2.1 0, y.2.2.1 1, y.2.2.1 2) =
    (NativeRouting.configured tables load).factorTriple input.outerPoint d at ok
  rw [fixed] at ok
  funext i
  fin_cases i
  · exact congrArg Prod.fst ok
  · exact congrArg (fun t => t.2.1) ok
  · exact congrArg (fun t => t.2.2) ok


set_option maxHeartbeats 600000 in
theorem proves_outer (members ms : HostedMembers o.bundle ss) (targets : Fin ss.length → F128)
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
        (∀ i, out.2.2.2.1 i = (ms i).outputs d (tailPoint (ss.get i).windowLength out.1)) ∧ P)) :
    (outer tables load members targets rest).Proves s d (Lanes tables load d ∧ P) := by
  let sh := outerShape dom.logT
  let q := hostProtocolSpec sh ss
  let claims : Fin (sh.claimCount + ss.length) → F128 := Fin.append ![0] targets
  let script := Choreo.challenge (Fin (6 + dom.logT) → F128) fun tau =>
    hostProtocol (outerNative tables load tau) members claims
  have absent : deferredMember ss = .none := by
    simp [deferredMember]
    exact off
  have next (tr : OracleTranscript (OracleProtocolSpec.challenge (Fin (6 + dom.logT) → F128) q)) :
      let y := (script.eval d tr).2
      (rest y.1).Proves s y.2
        ((y.1, y.2) ∈ hostOutputLanguage (outerNative tables load tr.1) ms ∧ P) := by
    rcases tr with ⟨tau, t⟩
    dsimp only [script, Choreo.eval]
    rw [Reduce.Cycles.host_data]
    refine (tail _).mono ?_
    rintro ⟨valid, reports, extra⟩
    refine ⟨⟨factors tables load d tau _ valid, reports, ?_⟩,extra⟩
    rw [absent]
    exact host_last _ _ _ _ _ absent
  apply Batches.Proves.and
  · refine Batches.proves_step (M := fun tr =>
      (script.eval d tr).2 ∈ hostOutputLanguage (outerNative tables load tr.1) ms) ?_
      (fun tr => (next tr).mono And.left)
    have start := first_draw tables load d
    refine Batches.changeSampler (u := @Choreo.HasUniformChallenges.append (Tau dom.logT) (fun _ => q)
      inferInstance (fun _ => inferInstance))
      (e := errors (p := Tau dom.logT) (q := q) (fun _ => nodeError (6 + dom.logT))
        (hostRbrError sh ss)) ?_ ?_
    · refine start.append ?_
      rintro ⟨tau,⟨⟩⟩
      let part := outerNative tables load tau
      have secure := host_round_by_round_sound part ms ⟨outer_terms _ _ _, terms tau⟩
      refine (soundAt_of_verifier secure claims d).mono ?_ ?_
      · intro ok
        have zero := ok.1 0
        exact (lane_sum tables load d tau).symm.trans
          (zero.symm.trans (Fin.append_left (![0] : Fin 1 → F128) targets 0))
      · intro tr ok
        unfold Valid
        rw [PhysicalSparse.host_eval_eq part ms members same claims d tr]
        exact ok
    · rintro ⟨_ | ⟨⟨⟩,n⟩, h⟩
      · change nodeError (6 + dom.logT) ≤ price s .spartanOuter 2 0
        rw [outer_tau_price, time]
      · exact (outer_host_price deg ⟨n,h⟩).le
  · exact Batches.proves_step (M := fun _ => P) (.direct fun _ h => h.2)
      (fun tr => (next tr).mono And.right)

end BinaryJoltQed.Piop.Composition.Configured
