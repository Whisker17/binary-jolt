import BinaryJoltQed.Piop.Composition.Proofs.Honest.GatherSlots
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Claims
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Price
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Flow

/-!
# The cycle transcript at the memory interface

On every transcript, all cycle members keep the same committed oracle and
receive the same point. The continuation sees exactly the router claims
computed from that point, the joint link data and the prover's openings.
The native and prefixed slot protocols carry polynomial identities at the seventeen earlier slot challenges for the same ledger prices.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.LinkProof

open Interactive Interaction Router Reduce.Ports PFunctor FreeM Ledger Verifier.Transcript
open Integer.Bridge Sumcheck Cycles.Core
open private members blocks rounds from BinaryJoltQed.Piop.Router.Cycles.Proofs.ConfiguredCore

variable {shape : Spec.Shape} {inst : Spec.Instance shape}
  {admitted : Verifier.Admitted} {bundle : OracleBundle}
  {oracles : Cycles.ConfiguredOracles admitted} {phase : Option Cycles.LinkPhase}
  {g : PortGeometry}

private theorem core_keeps {Stmt : Type} (batch : Cycles.MemberBatch admitted bundle Stmt)
    (lead : Fin batch.count) (input : Stmt) (data : bundle.Data)
    (tr : OracleTranscript (Cycles.configuredCoreSpec admitted.logT batch.count batch.Opening)) :
    ((Cycles.configuredCore admitted batch lead input).eval data tr).2.2 = data := by
  let tail := fun _ : Path (Cycles.quinticCodec.sumcheckProtocolSpec admitted.logT) =>
    OracleProtocolSpec.message batch.Opening fun _ => OracleProtocolSpec.done
  let rest := fun _ : Path (Batching.combineClaimsProtocolSpec (Fin batch.count → F128)) =>
    FreeM.append (Cycles.quinticCodec.sumcheckProtocolSpec admitted.logT) tail
  have fix (n : ℕ) (r : Fin n → F128) :
      ((members batch input).fixOracles r).f (fun _ => data) = fun _ => data := by
    induction n with
    | zero => rfl
    | succ n ih => exact ih (Fin.tail r)
  have kept (claim : F128 × (members batch input).Stmt admitted.logT)
      (t : OracleTranscript (Cycles.quinticCodec.sumcheckProtocolSpec admitted.logT)) :
      ((rounds batch input claim).eval data t).2.2 = fun _ => data := by
    unfold rounds
    dsimp only [Choreo.withInputOracles]
    erw [Choreo.eval_mapBundle, Summand.eval_sumcheckWith, Summand.eval_sumcheck_data]
    exact fix _ _
  rw [blocks, ← Generic.Transcript.append_split _ rest tr]
  erw [Choreo.eval_bind]
  dsimp only
  rw [← Generic.Transcript.append_split _ tail (Generic.Transcript.split _ rest tr).2]
  erw [Choreo.eval_bind]
  dsimp only
  erw [kept]
  rfl

/-- Even a rejecting transcript returns the unchanged oracle and a single joint opening. -/
theorem cycle_output (batch : Cycles.NativeConfiguration admitted oracles Unit phase)
    (data : oracles.bundle.Data)
    (tr : OracleTranscript (Cycles.configuredProtocolSpec admitted.logT phase batch.batch.count
      batch.batch.Opening)) :
    ∃ linked point opening, ((Cycles.configuredProtocol admitted phase batch none ()).eval
      data tr).2 = (batch.batch.output linked point opening, data) := by
  have core (linked : Cycles.LinkedStatement Unit phase)
      (t : OracleTranscript (Cycles.configuredCoreSpec admitted.logT batch.batch.count
        batch.batch.Opening)) :
      ∃ s point op, ((Cycles.configuredCore admitted batch.batch.toMemberBatch
        (batch.batch.firstRouter admitted none) linked).eval data t).2 =
        (batch.batch.output s point op, data) := by
    obtain ⟨point, op, eq⟩ := Cycles.Core.eval_output batch.batch.toMemberBatch
      (batch.batch.firstRouter admitted none) linked data t
    exact ⟨linked, point, op, Prod.ext eq (core_keeps _ _ _ _ _)⟩
  cases phase with
  | none => exact core () tr
  | some p =>
    let tail := fun _ : Path (Cycles.linkPhaseSpec p) =>
      Cycles.configuredCoreSpec admitted.logT batch.batch.count batch.batch.Opening
    rw [Cycles.configuredProtocol, ← Generic.Transcript.append_split _ tail tr]
    dsimp only [Choreo.withInputOracles]
    erw [Choreo.eval_bind]
    generalize (Generic.Transcript.split _ tail tr).1 = linkTr
    obtain ⟨draws, targets, ⟨⟩⟩ := linkTr
    exact core (Cycles.LinkedInput.mk () draws targets) _

/-- Reduce at the actual common point and with the exact link data seen by memory. -/
theorem Stage.run (batch : Cycles.NativeConfiguration admitted oracles Unit (linkPhase g))
    (checked : Stage batch (straddleLinkLoss g))
    (ht : admitted.logT = shape.logT) (hg : g = headerPorts shape)
    (data : oracles.bundle.Data) {ι : Type}
    (residual : ι → (Fin 17 → F128) → oracles.bundle.Data → Fin (2 ^ admitted.logT) → F128)
    (carried : (Fin 17 → F128) → oracles.bundle.Data → Prop)
    (rest : batch.batch.Out → Batches oracles.bundle)
    (tail : ∀ linked point opening,
      let output := batch.batch.output linked point opening
      let slot := (batch.view ()).slotPoint
      (rest output).Proves shape data
        ((output,data) ∈ batch.batch.outputClaims ∧ batch.pendingLinks slot linked.links data ∧
         carried slot data ∧ ∀ i, Protocol.EvalContext.mleAt point (residual i slot data) = 0)) :
    (Batches.applyBatch (Cycles.configuredProtocol admitted (linkPhase g) batch none) ()
      (PhaseMap.hosted .routerCycles (1 + (linkPhase g).isSome.toNat)) rest).Proves shape data
        (((),data) ∈ Cycles.configuredCarriedInputLanguage (linkPhase g) batch none residual carried) := by
  apply Batches.proves_apply (checked.tables residual carried)
    (fun n => (congrFun (cycle_charge shape _ _ _ _ ht hg) n).le)
  intro tr
  obtain ⟨linked, point, opening, eq⟩ := cycle_output batch data tr
  rw [eq]
  apply (tail linked point opening).mono
  rintro ⟨reported, targets, kept, vanish⟩
  obtain ⟨slot, cycle, links⟩ := checked.contract linked point opening
  have u : linked.statement = () := rfl
  rw [u] at slot
  let out := batch.batch.output linked point opening
  refine ⟨⟨reported, ?_⟩, ?_, ?_⟩
  · change batch.pendingLinks (batch.batch.outputSlotPoint out) (batch.batch.outputLinks out) data
    rw [show batch.batch.outputSlotPoint out = _ from slot,
      show batch.batch.outputLinks out = _ from links]
    exact targets
  · change carried (batch.batch.outputSlotPoint out) data
    rw [show batch.batch.outputSlotPoint out = _ from slot]
    exact kept
  · change ∀ i, Protocol.EvalContext.mleAt (batch.batch.outputCyclePoint out)
      (residual i (batch.batch.outputSlotPoint out) data) = 0
    rw [show batch.batch.outputCyclePoint out = _ from cycle,
      show batch.batch.outputSlotPoint out = _ from slot]
    exact vanish

end BinaryJoltQed.Piop.Composition.Configured.LinkProof

namespace BinaryJoltQed.Piop.Composition.Configured.LinkProof

open Interactive Interaction Router Reduce.Ports PFunctor FreeM Ledger Verifier.Transcript
open Hosted Integer.Bridge
open scoped ENNReal NNReal
open private nodeError_one from BinaryJoltQed.Piop.Ledger.Proofs.Statements
open private prefix_degree native_degree from BinaryJoltQed.Piop.Router.Slots.Proofs.Gathers

private theorem degrees (count : ℕ) :
    hostedDegrees 17 2 (List.replicate count (List.replicate 6 2 ++ List.replicate 11 1)) =
    List.replicate 17 2 := by
  let ds := List.replicate 6 2 ++ List.replicate 11 1
  have len : ds.length = 17 := by decide
  have maxlen : (List.replicate count ds).foldr (fun a b => max a.length b) 17 = 17 := by
    induction count <;> simp [List.replicate_succ, *]
  have bound (i : ℕ) : paddedDegree 17 ds.length ds.get i ≤ 2 := by
    unfold paddedDegree
    split
    · have h : ∀ j, ds.get j ≤ 2 := by decide
      exact h _
    · decide
  have round (i : Fin 17) :
      (List.replicate count ds).foldr (fun a b => max (paddedDegree 17 a.length a.get i) b)
        (paddedDegree 17 17 (fun _ => 2) i) = 2 := by
    clear maxlen
    induction count with
    | zero => simp [paddedDegree, i.isLt]
    | succ k ih => rw [List.replicate_succ, List.foldr_cons, ih, max_eq_right (bound _)]
  unfold hostedDegrees
  dsimp only
  rw [maxlen]
  apply List.ext_getElem
  · simp
  intro i hi hj
  rw [List.getElem_ofFn, List.getElem_replicate]
  exact round ⟨i, by simpa using hi⟩

private theorem slot_cost {shape : Spec.Shape} {p : Phase}
    (h : p ∈ routerSlotsPhases ((ScheduleInputs.ofShape shape).hosted .routerSlots)) :
    bridgeCharge shape (some p.id) = p.error := by
  apply charge_of_mem
  simp only [ledger, List.mem_append]
  exact .inl (.inl (.inl (.inl (.inl (.inl (.inl (.inr h)))))))

private theorem slot_draw (shape : Spec.Shape) (i : ℕ) (hi : i < 2) :
    (Fintype.card F128 : ℝ≥0∞)⁻¹ = bridgeCharge shape (some ⟨.routerSlots,0,.draw i⟩) := by
  rw [← nodeError_one]
  symm
  interval_cases i
  · exact slot_cost (p := ⟨⟨.routerSlots,0,.draw 0⟩,"router.slots claim coefficients",.binary 1⟩)
      (List.mem_append_left _ List.mem_cons_self)
  · exact slot_cost (p := ⟨⟨.routerSlots,0,.draw 1⟩,"router.slots batching",.binary 1⟩)
      (List.mem_append_left _ (List.mem_cons_of_mem _ List.mem_cons_self))

private theorem slot_round (shape : Spec.Shape) (i : ℕ) (hi : i < 17) :
    nodeError 2 = bridgeCharge shape (some ⟨.routerSlots,0,.round i⟩) := by
  symm
  apply slot_cost (p := ⟨⟨.routerSlots,0,.round i⟩,"router.slots round",.binary 2⟩)
  apply List.mem_append_right
  simp only [hostedRoundPhases, ScheduleInputs.ofShape, degrees, roundPhases, List.map_replicate]
  apply List.mem_map.mpr
  refine ⟨(.binary 2, i), ?_, rfl⟩
  apply List.mem_zipIdx_iff_getElem?.mpr
  rw [List.getElem?_eq_getElem (by simpa using hi), List.getElem_replicate]

/-- Price the native slot protocol at the labels of the configured host. -/
theorem native_slots_charge (shape : Spec.Shape) :
    Slots.routerSlotsRoundError = bridgeCharge shape ∘ PhaseMap.hosted .routerSlots 2 := by
  funext c
  rcases c with ⟨_ | ⟨⟨⟩, _ | ⟨⟨⟩, child⟩⟩, h⟩
  · exact slot_draw shape 0 (by decide)
  · exact slot_draw shape 1 (by decide)
  · let n : ChallengeNode oracleRoles (FreeM.append
        (Slots.quadraticCodec.sumcheckProtocolSpec Slots.slotCount) fun _ =>
          Slots.foldProtocolSpec) := ⟨child,h⟩
    obtain ⟨hi, eq⟩ := codec_cost Slots.quadraticCodec Slots.slotCount (Protocol.Router → F128) n
    refine eq.trans ?_
    let i := PhaseMap.localIndex n
    change nodeError 2 = bridgeCharge shape (some ⟨.routerSlots,0,
      if 1 + (1 + i) < 2 then .draw (1 + (1 + i)) else .round (1 + (1 + i) - 2)⟩)
    rw [ite_eq_right (by omega), show 1 + (1 + i) - 2 = i by omega]
    exact slot_round shape i hi

private theorem scheduled_cost (bound : ℕ) (deg : ℕ → ℕ) (n : ℕ)
    (cost : ∀ i < n, deg i = 2) (tail : OracleProtocolSpec)
    (e : ChallengeNode oracleRoles tail → ℝ≥0∞) (m : ℕ)
    (rest : ∀ t, PhaseMap.localIndex t < m ∧ e t = nodeError 2)
    (c : ChallengeNode oracleRoles
      (FreeM.append (scheduledSumcheckProtocolSpec bound deg n) fun _ => tail)) :
    PhaseMap.localIndex c < n + m ∧
      combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (scheduledSumcheckProtocolSpec bound deg n)
        (fun _ => tail) (scheduledRbrError bound deg n) (fun _ => e) c = nodeError 2 := by
  induction n with
  | zero =>
    rw [Nat.zero_add]
    exact rest c
  | succ n ih =>
    rcases c with ⟨_ | ⟨_, _ | ⟨⟨⟩, child⟩⟩, h⟩
    · exact nomatch h
    · refine ⟨Nat.lt_of_le_of_lt (Nat.zero_le n) (by omega : n < n + 1 + m), ?_⟩
      change (((deg n : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞) = _
      rw [ENNReal.coe_div (by simp : (Fintype.card F128 : ℝ≥0) ≠ 0), ENNReal.coe_natCast,
        ENNReal.coe_natCast, cost n (Nat.lt_succ_self _)]
      rfl
    · obtain ⟨lt, eq⟩ := ih (fun _ h => cost _ (Nat.lt_succ_of_lt h)) ⟨child,h⟩
      refine ⟨?_, eq⟩
      exact (Nat.add_lt_add_left (Nat.add_lt_add_left lt 1) 0).trans_eq (by omega)

private theorem end_charge {s : OracleProtocolSpec} (e : ChallengeNode oracleRoles s → ℝ≥0∞)
    (f : ℕ → ℝ≥0∞) (he : ∀ c, e c = f (PhaseMap.localIndex c))
    (c : ChallengeNode oracleRoles (FreeM.append s fun _ => OracleProtocolSpec.done)) :
    combineDraw (m := fun _ => ℝ≥0∞) oracleRoles s (fun _ => OracleProtocolSpec.done)
      e (fun _ _ => 0) c = f (PhaseMap.localIndex c) := by
  induction s generalizing f with
  | pure => exact c.val.elim
  | liftBind a k ih =>
    rcases c with ⟨x | ⟨x, n⟩, h⟩
    · exact he ⟨.inl x, h⟩
    · let w := match Interaction.TwoParty.Lens.owner oracleRoles a with
        | .sender => 0
        | .receiver => 1
      exact ih x (fun n => e ⟨.inr ⟨x,n.val⟩,n.property⟩) (fun j => f (w+j))
        (fun n => he ⟨.inr ⟨x,n.val⟩,n.property⟩) ⟨n,h⟩

private theorem prefix_price (shapes : List MemberShape) (hs : Slots.GatherShape shapes)
    (c : ChallengeNode oracleRoles (prefixProtocolSpec Slots.slotsShape shapes wordBits)) :
    PhaseMap.localIndex c < 18 ∧ prefixRbrError Slots.slotsShape shapes wordBits c =
      if PhaseMap.localIndex c = 0 then nodeError 1 else nodeError 2 := by
  rcases c with ⟨_ | ⟨⟨⟩, child⟩, h⟩
  · exact ⟨by exact Nat.zero_lt_succ _, nodeError_one.symm⟩
  let post := OracleProtocolSpec.message (Fin Slots.slotsShape.valueCount → F128)
    fun _ => OracleProtocolSpec.done
  let finish := FreeM.append (prefixTailProtocolSpec Slots.slotsShape wordBits) fun _ => post
  let rest := OracleProtocolSpec.message F128 fun _ => finish
  let ds := degreeLeftOf (prefixDegreeSchedule Slots.slotsShape shapes wordBits)
  let high := Finset.univ.sup (prefixDegreeSchedule Slots.slotsShape shapes wordBits)
  let tail := degreeLeftOf (prefixTailDegreeSchedule Slots.slotsShape wordBits)
  let cost := combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (prefixTailProtocolSpec Slots.slotsShape wordBits) (fun _ => post)
    (scheduledRbrError (nativeMaxDegree Slots.slotsShape) tail 11) (fun _ _ => 0)
  let extra := combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (OracleProtocolSpec.message F128 fun _ => OracleProtocolSpec.done) (fun _ => finish)
    (fun _ => 0) (fun _ => cost)
  have tail_cost (t : ChallengeNode oracleRoles rest) :
      PhaseMap.localIndex t < 11 ∧ extra t = nodeError 2 := by
    rcases t with ⟨_ | ⟨_, t⟩, h⟩
    · exact nomatch h
    have tail_deg (i : ℕ) (hi : i < 11) : tail i = 2 := by
      unfold tail degreeLeftOf
      rw [dite_eq_left (show i < Slots.slotsShape.rounds - wordBits from hi)]
      rfl
    obtain ⟨ht, he⟩ := scheduled_cost (nativeMaxDegree Slots.slotsShape) tail 11 tail_deg
      post (fun _ => 0) 0 (by
        rintro ⟨_ | ⟨_,e⟩, h⟩
        · exact nomatch h
        · cases e) ⟨t,h⟩
    exact ⟨lt_of_eq_of_lt (Nat.zero_add _) ht, he⟩
  have hd (i : ℕ) (hi : i < wordBits) : ds i = 2 := by
    unfold ds degreeLeftOf
    rw [dite_eq_left hi]
    exact prefix_degree shapes hs _
  let n : ChallengeNode oracleRoles (FreeM.append
    (prefixHeadProtocolSpec Slots.slotsShape shapes wordBits) fun _ => rest) := ⟨child,h⟩
  obtain ⟨lt, eq⟩ := scheduled_cost high ds wordBits hd rest extra 11 tail_cost n
  change PhaseMap.localIndex n < 17 at lt
  refine ⟨?_, ?_⟩
  · exact (Nat.add_lt_add_left lt 1).trans_eq (by decide)
  · change _ = if 1 + PhaseMap.localIndex n = 0 then _ else _
    rw [ite_eq_right (by omega)]
    exact eq

/-- The gather prefix has two preliminary draws followed by seventeen quadratic rounds. -/
theorem prefixed_slots_charge (shape : Spec.Shape) (shapes : List MemberShape)
    (hs : Slots.GatherShape shapes) :
    Slots.prefixedRoundError shapes = bridgeCharge shape ∘ PhaseMap.hosted .routerSlots 2 := by
  funext c
  rcases c with ⟨_ | ⟨⟨⟩, child⟩, h⟩
  · exact slot_draw shape 0 (by decide)
  · let label (i : ℕ) := bridgeCharge shape (some ⟨.routerSlots, 0,
      if 1 + i < 2 then .draw (1 + i) else .round (1 + i - 2)⟩)
    refine end_charge (prefixRbrError Slots.slotsShape shapes wordBits) label ?_ ⟨child,h⟩
    intro c
    obtain ⟨lt, eq⟩ := prefix_price shapes hs c
    rw [eq]
    unfold label
    split
    · rename_i zero
      rw [zero, nodeError_one]
      exact slot_draw shape 1 (by decide)
    · rw [ite_eq_right (by omega)]
      exact slot_round shape _ (by omega)

end BinaryJoltQed.Piop.Composition.Configured.LinkProof

namespace BinaryJoltQed.Piop.Composition.Configured.LinkProof

open Interactive Interaction Router Reduce.Ports Ledger Verifier.Transcript MvPolynomial
open Integer.Bridge
open scoped ENNReal

variable {shape : Spec.Shape} {admitted : Verifier.Admitted} {bundle : OracleBundle}
  {oracles : Cycles.ConfiguredOracles admitted} {g : PortGeometry}

private theorem links_at_point {phase : Option Cycles.LinkPhase} {n : ℕ}
    (p : Cycles.ConfiguredResidual phase n) (links : Cycles.LinkData phase)
    (z : Fin n → F128) :
    eval z (Cycles.restrictLinks p links) = eval (Sum.elim links.draws z) p := by
  unfold Cycles.restrictLinks
  rw [← aeval_eq_eval, aeval_bind₁, aeval_eq_eval]
  have point : (fun i => aeval z (Sum.elim (fun j => C (links.draws j)) X i)) =
      Sum.elim links.draws z := by
    funext i
    cases i <;> simp
  rw [point]

/-- A joint residual may use the entire link draw and the cycle point. The two
degree bounds are separate because the verifier samples all link draws at once. -/
theorem Stage.run_polynomials (batch : Cycles.NativeConfiguration admitted oracles Unit (linkPhase g))
    (checked : Stage batch (straddleLinkLoss g))
    (ht : admitted.logT = shape.logT) (hg : g = headerPorts shape)
    (data : oracles.bundle.Data) {ι : Type}
    (residual : ι → (Fin 17 → F128) → oracles.bundle.Data →
      Cycles.ConfiguredResidual (linkPhase g) admitted.logT)
    (carried : (Fin 17 → F128) → oracles.bundle.Data → Prop)
    (degree : ∀ i x d j, (residual i x d).degreeOf (.inr j) ≤ 2)
    (budget : ∀ i x d, (∑ j, (residual i x d).degreeOf (.inl j)) ≤ straddleLinkLoss g)
    (rest : batch.batch.Out → Batches oracles.bundle)
    (tail : ∀ linked point opening,
      let output := batch.batch.output linked point opening
      let slot := (batch.view ()).slotPoint
      (rest output).Proves shape data
        ((output,data) ∈ batch.batch.outputClaims ∧ batch.pendingLinks slot linked.links data ∧
         carried slot data ∧ ∀ i, eval (Sum.elim linked.links.draws point) (residual i slot data) = 0)) :
    (Batches.applyBatch (Cycles.configuredProtocol admitted (linkPhase g) batch none) ()
      (PhaseMap.hosted .routerCycles (1 + (linkPhase g).isSome.toNat)) rest).Proves shape data
        (((),data) ∈ Cycles.configuredPolynomialInputLanguage (linkPhase g) batch none residual carried) := by
  apply Batches.proves_apply (checked.polynomials residual carried degree (fun i x d =>
    ENNReal.div_le_div_right (Nat.cast_le.mpr (budget i x d)) _))
    (fun n => (congrFun (cycle_charge shape _ _ _ _ ht hg) n).le)
  intro tr
  obtain ⟨linked, point, opening, eq⟩ := cycle_output batch data tr
  rw [eq]
  apply (tail linked point opening).mono
  rintro ⟨reported, targets, kept, vanish⟩
  obtain ⟨slot, cycle, links⟩ := checked.contract linked point opening
  have u : linked.statement = () := rfl
  rw [u] at slot
  let out := batch.batch.output linked point opening
  refine ⟨⟨reported, ?_⟩, ?_, ?_⟩
  · change batch.pendingLinks (batch.batch.outputSlotPoint out) (batch.batch.outputLinks out) data
    rw [show batch.batch.outputSlotPoint out = _ from slot,
      show batch.batch.outputLinks out = _ from links]
    exact targets
  · change carried (batch.batch.outputSlotPoint out) data
    rw [show batch.batch.outputSlotPoint out = _ from slot]
    exact kept
  · intro i
    change eval (batch.batch.outputCyclePoint out)
      (Cycles.restrictLinks (residual i (batch.batch.outputSlotPoint out) data)
        (batch.batch.outputLinks out)) = 0
    rw [show batch.batch.outputCyclePoint out = _ from cycle,
      show batch.batch.outputSlotPoint out = _ from slot,
      show batch.batch.outputLinks out = _ from links, links_at_point]
    exact vanish i

/-- The memory router report determines every component of the cycle vector,
including the optional advice, increment and family counts. -/
theorem values_of_router (native : Memory.Bytecode.NativeConfiguration admitted)
    (trace : bundle.Data → BitTable admitted) (records : bundle.Data → List Rv64i.StraddleRecord)
    (input : Cycles.Input admitted) (data : bundle.Data) (point : Fin admitted.logT → F128)
    (linked : Cycles.LinkedStatement Unit (linkPhase g)) (advice : Bool)
    (values : CycleValues advice (g.occupied .load) (g.occupied .store))
    (opening : StraddleOpening (g.occupied .load) (g.occupied .store))
    (claims : RouterClaims admitted g)
    (reported : claims = routerClaims g input point values linked opening)
    (base : claims.values = nativeValues native (records data) input.slotPoint point (trace data))
    (adviceEq : advice = true → claims.advice = Protocol.EvalContext.mleAt point
      (Protocol.Tables.fetch admitted.widths (fieldTable (trace data))
        (Memory.Bytecode.adviceRowTable native)))
    (incrementEq : g.occupied .load = true → claims.increment =
      Cycles.tableAt admitted (Protocol.Tables.incTable (fieldTable (trace data)))
        (Protocol.EvalContext.slice input.slotPoint 0 6) point)
    (countEq : ∀ f ∈ occupiedFamilies g, claims.count f = Protocol.EvalContext.mleAt point
      (Constraints.Run.familyCount (records data) (f == .store))) :
    values = routerValues native trace records input (g.occupied .load) advice (g.occupied .store)
      point data := by
  subst claims
  cases values
  unfold routerValues
  congr 1
  · funext h
    simpa only [routerClaims, CycleValues.adviceValue, dite_eq_left h] using adviceEq h
  · funext h
    have occ : StraddleFamily.load ∈ occupiedFamilies g :=
      List.mem_filter.mpr ⟨by simp, h⟩
    have count := countEq _ occ
    simp only [routerClaims, dite_eq_left h] at count
    exact count
  · funext h
    have occ : StraddleFamily.store ∈ occupiedFamilies g :=
      List.mem_filter.mpr ⟨by simp, h⟩
    have count := countEq _ occ
    simp only [routerClaims, dite_eq_left h] at count
    exact count
  · funext h
    simpa only [routerClaims, CycleValues.incrementValue, dite_eq_left h] using incrementEq h

end BinaryJoltQed.Piop.Composition.Configured.LinkProof
