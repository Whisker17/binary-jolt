import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Outer
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.OuterSupport
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CompressedBudget
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RouteCycles
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.StagedBind

/-!
# Recovering the routed lanes from the unreserved outer batch

The native slot language fixes the three factors at the terminal point of
the actual host. Its zero claim then tests the multilinear extension of the
lane residuals at the earlier equality draw. The exchange certificate is
needed only on passing outer transcripts, before any registration replies.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.OuterLaneRecovery

open scoped ENNReal
open Interactive Interaction OracleComp PFunctor FreeM Hosted Verifier Verifier.Transcript Protocol
open Ledger Ledger.Epoch1
open Spec.Epoch1 (Shape Instance)
open Commitment (Bundle reader)
open CrossingRegistration
open CrossingRegistration.AdmittedShape (Auxiliary)
open Router.Slots (Checked Errors)
open BinaryDraws (price)
open private eval_vertex from BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Host
open private Composition.Configured.host_last from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Outer
open private OuterSupport.cubic OuterSupport.terms OuterSupport.projected from
  BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.OuterSupport
open private IndexedOuter.batch IndexedOuter.reindex from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.IndexedOuter
open private BinaryDraws.charge from BinaryJoltQed.Piop.Composition.Proofs.Reduction.Prices
open private OuterBind.front_eval from BinaryJoltQed.Piop.Composition.Proofs.Reduction.BindOuter
open private CrossingRegistration.uniform_tree from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.StagedBind

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

variable {s : Shape} {t : ℕ} {B : OracleBundle}

private def laneTable (w : Fin 448 → Fin (2 ^ t) → F128) : Fin (2 ^ (6 + t)) → F128 :=
  Protocol.SpartanOuter.rowCycleCube (logT := t)
    (Tables.laneResidual Encoding.theta w) ∘ finFunctionFinEquiv.symm

private theorem lanes_zero (w : Fin 448 → Fin (2 ^ t) → F128)
    (h : ∀ k, laneTable w k = 0) :
    ∀ i j, Tables.laneResidual Encoding.theta w i j = 0 := by
  intro i j
  let x := (finFunctionFinEquiv.symm i : Fin 6 → Fin 2)
  let y := (finFunctionFinEquiv.symm j : Fin t → Fin 2)
  have eq := h (finFunctionFinEquiv (Fin.append x y))
  have lo : BooleanTable.low (Fin.append x y) = x := funext fun k => Fin.append_left _ _ _
  have hi : BooleanTable.high (Fin.append x y) = y := funext fun k => Fin.append_right _ _ _
  simpa only [laneTable, Function.comp_apply, Equiv.symm_apply_apply,
    Protocol.SpartanOuter.rowCycleCube, lo, hi, BooleanTable.index, x, y,
    Equiv.apply_symm_apply] using eq

private theorem lane_sum (table : B.Data → Fin 448 → Fin (2 ^ t) → F128)
    (tau : Fin (6 + t) → F128) (d : B.Data) :
    cubeSum ((routedPart (bundle := B) table tau).summand 0 d) =
      EvalContext.mleAt tau (laneTable (table d)) := by
  change cubeSum (Integer.Bridge.boundedPolynomial 3
    (routedResidual (bundle := B) table tau d)) = _
  rw [OuterSupport.cubic (B := B) table tau d, cubeSum, EvalContext.mleAt,
    ← finFunctionFinEquiv.sum_comp]
  refine Finset.sum_congr rfl fun vertex _ => ?_
  have value (factor : Fin 64 → Fin (2 ^ t) → F128) :
      MvPolynomial.eval ((![0, 1] : Fin 2 → F128) ∘ vertex)
        (MvPolynomial.MLE' ((Protocol.SpartanOuter.rowCycleCube (logT := t) factor) ∘
          finFunctionFinEquiv.symm)) =
        Protocol.SpartanOuter.rowCycleCube (logT := t) factor vertex := by
    exact (eval_vertex vertex ((Protocol.SpartanOuter.rowCycleCube (logT := t) factor) ∘
      finFunctionFinEquiv.symm)).trans (by rw [Function.comp_apply, Equiv.symm_apply_apply])
  simp only [routedResidual, map_mul, map_add, value, laneTable, Function.comp_apply,
    Equiv.symm_apply_apply]
  exact congrArg (· * _) (eval_vertex vertex (fun idx => Protocol.eq tau (Protocol.bits idx)))

/-- The equality point consumes one row. The next receiver batches the single
native claim, and every remaining receiver is a cubic round. -/
theorem outer_prices (s : Shape) :
    let rate := price (s := IndexedOuter.spec s) (PublicRows.outerRows s)
    rate ⟨.inl ⟨⟩, rfl⟩ = nodeError (6 + s.logT) ∧
    ∀ tau : Fin (6 + s.logT) → F128,
      errChild oracleRoles rate tau = hostRbrError (outerShape s.logT) [] := by
  intro rate
  constructor
  · change BinaryDraws.charge (PublicRows.outerRows s) (PublicRows.outerRows s).length 0 = _
    rw [BinaryDraws.charge, List.take_length]
    rfl
  intro tau
  let n := 6 + s.logT
  let rows := PublicRows.outerRows s
  let cost := fun j => BinaryDraws.charge rows rows.length (1 + j)
  have degree (j : Fin (hostRounds (outerShape s.logT) [])) :
      degreeSchedule (outerShape s.logT) [] j = 3 := by
    have hj : j.val < n := j.isLt
    change paddedDegree n n (fun _ => 3) j.val = 3
    have active : n - n ≤ j.val ∧ j.val < n := ⟨by omega, hj⟩
    rw [paddedDegree, dite_eq_left active]
  have first : cost 0 = nodeError 1 := by
    unfold cost BinaryDraws.charge
    rw [List.take_length]
    rfl
  have later (j : ℕ) (hj : j < hostRounds (outerShape s.logT) []) :
      cost (1 + j) = nodeError 3 := by
    have bound : j < (List.replicate (6 + s.logT) 3).length := by
      rw [List.length_replicate]
      exact hj
    unfold cost BinaryDraws.charge
    rw [List.take_length]
    simp only [rows, PublicRows.outerRows, Nat.one_add, List.getElem?_cons_succ,
      PublicRows.roundRows, PublicRows.roundNodes, List.getElem?_map, List.getElem?_zipIdx,
      List.getElem?_eq_getElem bound, List.getElem_replicate, Option.map_some, Option.getD_some]
    rfl
  funext c
  exact (Composition.Configured.host_cost (outerShape s.logT) [] 3 degree cost first later c).symm

/-- Reindex the terminal statement together with the entire host, including
its equality draw. No choice of a terminal point is made by the continuation. -/
private theorem batch_checked (s : Shape) (time : s.logT = t)
    (table : B.Data → Fin 448 → Fin (2 ^ t) → F128) (d : B.Data)
    (post : Router.Slots.Input ⟨t⟩ → Prop)
    (factors : ∀ (tau : Fin (6 + t) → F128) (y : HostOutput (outerShape t) []),
      post (slotInput (domain := ⟨t⟩) (shapes := []) y) →
      y.2.2.1 = (routedPart (bundle := B) table tau).values d (tailPoint (6 + t) y.1)) :
    Checked (IndexedOuter.reindex time
      (IndexedOuter.batch (routedPart (bundle := B) (logT := t) table))) d
      (∀ row cycle, Tables.laneResidual Encoding.theta (table d) row cycle = 0)
      (fun y _ => post (cast (congrArg (fun n => Router.Slots.Input ⟨n⟩) time)
        (slotInput (domain := ⟨s.logT⟩) (shapes := []) y)))
      (price (PublicRows.outerRows s)) := by
  subst t
  let native := routedPart (bundle := B) (logT := s.logT) table
  change Checked (IndexedOuter.batch native) d _
    (fun y _ => post (slotInput (domain := ⟨s.logT⟩) (shapes := []) y)) _
  unfold IndexedOuter.batch
  refine Checked.draw (fun tau => EvalContext.mleAt tau (laneTable (table d)) = 0) ?_ ?_
  · intro bad
    rw [(outer_prices s).1]
    exact Memory.Read.prob_mle_zero (laneTable (table d)) (fun h => bad (lanes_zero (table d) h))
  intro tau
  rw [(outer_prices s).2 tau]
  have sound := host_round_by_round_sound (native tau) (shapes := []) noMembers
    ⟨OuterSupport.terms (B := B) table tau, fun j => j.elim0⟩
  rw [Choreo.rbrSoundness_iff_uniformDraw] at sound
  refine Checked.of_sound (s := hostProtocol (native tau) (shapes := []) noMembers)
    (a := ![0]) (d := d) sound ?_ ?_
  · intro input
    exact (lane_sum (B := B) table tau d).symm.trans (input.1 0).symm
  intro tr valid
  refine ⟨?_, fun j => j.elim0, ?_⟩
  · rw [Reduce.Cycles.host_data]
    exact factors tau _ valid
  · exact Composition.Configured.host_last (native tau) (ss := []) noMembers ![0] d tr rfl

private theorem factors_of_input (i : Instance s) (d : (Bundle s).Data)
    (tau : Fin (6 + (reader i).admitted.logT) → F128)
    (y : HostOutput (outerShape (reader i).admitted.logT) [])
    (ok : (slotInput (domain := ⟨(reader i).admitted.logT⟩) (shapes := []) y, d.2) ∈
      Router.Slots.inputLanguage (ResumeCycles.routing i)) :
    y.2.2.1 = (IndexedOuter.part i tau).values d
      (tailPoint (6 + (reader i).admitted.logT) y.1) := by
  let n := (reader i).admitted.logT
  let point := tailPoint (6 + n) y.1
  let input := slotInput (domain := ⟨n⟩) (shapes := []) y
  let atPoint : Router.Slots.OuterPoint ⟨n⟩ := ⟨List.ofFn point, by simp [point]⟩
  have fixed : input.outerPoint = atPoint := by
    apply Subtype.ext
    change List.ofFn (fun j : Fin 6 => point (Fin.castAdd n j)) ++
      List.ofFn (fun j => point (Fin.natAdd 6 j)) = List.ofFn point
    rw [← List.ofFn_fin_append, Fin.append_castAdd_natAdd]
  change (y.2.2.1 0, y.2.2.1 1, y.2.2.1 2) =
    (ResumeCycles.routing i).factorTriple input.outerPoint d.2 at ok
  rw [fixed] at ok
  have projected := congrArg (fun w : Fin 448 → Fin (2 ^ n) → F128 =>
    (Router.Slots.outerFactor atPoint (Tables.laneA w),
      Router.Slots.outerFactor atPoint (Tables.laneB Encoding.theta w),
      Router.Slots.outerFactor atPoint (Tables.laneC Encoding.theta w)))
    (OuterSupport.projected i d)
  have triple := ok.trans projected.symm
  funext j
  fin_cases j
  · exact congrArg Prod.fst triple
  · exact congrArg (fun x => x.2.1) triple
  · exact congrArg (fun x => x.2.2) triple

variable (off : s.placement.integer = none) (i : Instance s)

/-- The postcondition is just the native statement passed to registration.
Its three values must be correct on the original sheets at the reported point.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_batch`,
`crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::from_upstream_with_routes` -/
theorem checked_outer (d : (Bundle s).Data) :
    Checked (IndexedOuter.run off i) d
      (∀ row cycle, Tables.laneResidual Encoding.theta (IndexedOuter.witness i d) row cycle = 0)
      (fun y _ => (OuterBind.forward i y, d.2) ∈
        Router.Slots.inputLanguage (ResumeCycles.routing i))
      (price (PublicRows.outerRows s)) :=
  batch_checked (B := Bundle s) s (IndexedOuter.time i) (IndexedOuter.witness i) d
    (fun input => (input, d.2) ∈ Router.Slots.inputLanguage (ResumeCycles.routing i))
    (factors_of_input i d)

variable (route : UnreservedVerifier.Route) (a : Auxiliary) (d : (Bundle s).Data)

/-- The remaining obligation is a checked tree for the entire native exchange,
including rejected messages and every selection. The route is fixed before
the outer transcript. No truth of the three input claims is assumed. -/
def NativeContinuation : Prop :=
  letI : Choreo.HasUniformChallenges (RunSlots.exchangeWire i) :=
    @GroupedSlots.wireUniform i.frame (ResumeCycles.localTail i).spec
      ⟨(ResumeCycles.localTail i).uniform⟩
  ∀ tr : OracleTranscript (IndexedOuter.spec s),
    let out := (IndexedOuter.run off i).eval d tr
    let input := OuterBind.forward i out.2.1
    (∀ chk ∈ out.1, chk.holds = true) →
      Checked (RunSlots.exchange off i route input) d.2
        ((input, d.2) ∈ Router.Slots.inputLanguage (ResumeCycles.routing i))
        (fun _ _ => True) (CompressedBudget.exchangeRate i a)

/-- The continuation may be proved with the original sheets' live pointers
for every selection. Only the verifier evaluations are transported. -/
theorem of_sheet_route
    (next : NativeContinuation off i (RunSlots.routeAt i d.2) a d) :
    NativeContinuation off i route a d := by
  refine fun tr pass => ?_
  obtain ⟨tree⟩ := next tr pass
  refine ⟨tree.weaken (fun h => h) ?_⟩
  intro tail valid
  let input := OuterBind.forward i ((IndexedOuter.run off i).eval d tr).2.1
  have same := (RouteCycles.exchange_at off i route input d.2 tail).1
  rw [same] at valid
  exact valid

/-- Graft only at the actual evaluated report. A failed outer check stays
false through every extension. The enabled empty front remains in the script.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
theorem checked_run (next : NativeContinuation off i route a d) :
    Checked (p := WireShape.localWire i) (RunSlots.run off i route) d
      (∀ row cycle, Tables.laneResidual Encoding.theta (IndexedOuter.witness i d) row cycle = 0)
      (fun _ _ => True) (CompressedBudget.localRate i a) := by
  let : Choreo.HasUniformChallenges (RunSlots.exchangeWire i) :=
    @GroupedSlots.wireUniform i.frame (ResumeCycles.localTail i).spec
      ⟨(ResumeCycles.localTail i).uniform⟩
  have body := Checked.bind_evaluated (q := RunSlots.exchangeWire i)
    (k := OuterBind.callback i (RunSlots.exchange off i route))
    (cost := CompressedBudget.exchangeRate i a) (post := fun _ _ => True)
    (checked_outer off i d) (fun tr pass => by
      have kept : ((IndexedOuter.run off i).eval d tr).2.2 = d := (OuterBind.handoff off i d tr).2.1
      rw [kept]
      obtain ⟨child⟩ := next tr pass
      refine ⟨child.weaken id ?_⟩
      intro tail valid
      unfold OuterBind.callback at valid
      erw [Choreo.eval_mapBundle] at valid
      exact valid)
  obtain ⟨tree⟩ := body
  refine ⟨tree.weaken (fun h => h) ?_⟩
  intro tr valid
  unfold RunSlots.run OuterBind.run at valid
  erw [OuterBind.front_eval] at valid
  exact ⟨fun chk hc => valid.1 chk (List.mem_append_right _ hc), valid.2⟩

private theorem align_checked {p q : OracleProtocolSpec}
    [u : Choreo.HasUniformChallenges p] [v : Choreo.HasUniformChallenges q]
    (eq : p = q) (script : Script B .empty Unit q) (data : B.Data) (state : Prop)
    (err : Errors q) (cert : Checked script data state (fun _ _ => True) err) :
    Checked (GroupedSlots.align eq script) data state (fun _ _ => True)
      (BudgetSlots.along eq err) := by
  cases eq
  exact CrossingRegistration.uniform_tree (u := v) (v := u) cert

/-- The actual shape-indexed verifier after the first message, priced at
each public challenge node, on arbitrary original sheets. -/
theorem checked_remaining (next : NativeContinuation off i route a d) :
    Checked (UnreservedVerifier.remaining off route i) d
      (∀ row cycle, Tables.laneResidual Encoding.theta (IndexedOuter.witness i d) row cycle = 0)
      (fun _ _ => True) (CompressedBudget.publicRate s) := by
  rw [(CompressedBudget.public_budget i a off).2]
  exact align_checked (WireShape.spec_eq i) (RunSlots.run off i route) d _
    (CompressedBudget.localRate i a) (checked_run off i route a d next)

/-- It suffices to prove the continuation with the decoded pointers at
each commitment. The public verifier keeps its original fixed route. -/
theorem remaining_sound
    (next : ∀ (j : Instance s) (data : (Bundle s).Data),
      NativeContinuation off j (RunSlots.routeAt j data.2) a data) :
    (Choreo.oracleVerifier (UnreservedVerifier.remaining off route)).rbrSoundness
      {input | ∀ row cycle,
        Tables.laneResidual Encoding.theta (IndexedOuter.witness input.1 input.2) row cycle = 0}
      Set.univ (CompressedBudget.publicRate s) := by
  rw [Choreo.rbrSoundness_iff_uniformDraw]
  apply Checked.sound
  intro j data
  exact checked_remaining off j route a data (of_sheet_route off j route a data (next j data))

/-- On supported plays the same reader point and return feed the exchange.
The incoming verdict and the complete appended observation survive both
immediate rejection and a selected slot continuation. -/
theorem support_iff (ok : Bool) :
    ∀ obs, obs ∈ support ((RunSlots.run off i route).jointRunAux () d ok) ↔
      ∃ mid ∈ support ((IndexedOuter.run off i).jointRunAux () d ok),
        let play := IndexedOuter.readerTranscript i mid.1
        let host := (hostProtocol (IndexedOuter.part i play.1) (shapes := []) noMembers ![0]).eval
          d play.2
        let input := slotInput (domain := ⟨(reader i).admitted.logT⟩) (shapes := []) host.2.1
        ∃ last ∈ support ((RunSlots.exchange off i route input).jointRunAux () d.2 mid.2.2.isSome),
          obs = ⟨Generic.Transcript.append (IndexedOuter.spec s) (fun _ => RunSlots.exchangeWire i)
            mid.1 last.1, last.2⟩ ∧
          RunSlots.Evaluated off i route input d.2 host.1
            ((RunSlots.run off i route).eval d obs.1) := by
  intro obs
  rw [RunSlots.run_support_iff]
  apply exists_congr
  intro mid
  apply and_congr_right
  intro _
  obtain ⟨_, _, forwarded⟩ := OuterBind.handoff off i d mid.1
  rw [forwarded]
  apply exists_congr
  intro last
  apply and_congr_right
  intro _
  refine ⟨fun same => ⟨same, ?_⟩, And.left⟩
  subst obs
  have casesAt := RunSlots.run_cases off i route d
    (Generic.Transcript.append (IndexedOuter.spec s)
      (fun _ => RunSlots.exchangeWire i) mid.1 last.1)
  simp only [Generic.Transcript.split_append] at casesAt
  exact casesAt

end BinaryJoltQed.Piop.Composition.Epoch1.OuterLaneRecovery
