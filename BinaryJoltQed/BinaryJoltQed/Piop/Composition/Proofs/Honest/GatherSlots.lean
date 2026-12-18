import BinaryJoltQed.Piop.Composition.Defs.Live
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Statements
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Composition
import BinaryJoltQed.Piop.Router.Slots.Proofs.Gathers

/-!
# Registration and the joint slot prefix

The native term and the registered gathers share the first six rounds. The prefix
returns both the five native folds and the residual for the cycle gather.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction OracleComp Router Verifier.Transcript Hosted Integer.Bridge
open private SlotProofs.prefix_eval from BinaryJoltQed.Piop.Integer.Bridge.Proofs.SlotTransfer

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

variable {bundle : OracleBundle} (view : BridgeView bundle)

/-- Both coverage draws preserve the tables and compute the gathers from the registered values. -/
theorem gather_coverage_complete (data : bundle.Data)
    (truth : (view.registration.endpointValues, data) ∈ coverageInputLanguage view) :
    ∀ o ∈ support ((coverageProtocol view view.registration.endpointValues).jointRunAux () data true),
      o.2.2 = some o.2.1.1 ∧ o.2.1.1.2 = data ∧
        (o.2.1.1.1, data) ∈ coverageOutputLanguage view ∧
        o.2.1.1.1.gatherValues = gatherValue view.registration view.live
          o.2.1.1.1.membershipPoint o.2.1.1.1.coefficients view.registration.endpointValues := by
  intro o ho
  have complete := Reduce.Cycles.perfect_of_complete (coverage_complete view)
  obtain ⟨accepted, reported⟩ := complete (view.registration.endpointValues, data) () truth o ho
  simp only [coverageProtocol, Choreo.withInputOracles, Choreo.jointRunAux_challenge,
    Choreo.jointRunAux_finish, Choreo.support_simulateQ_liftChalChallenge, mem_support_bind_iff,
    mem_support_pure_iff] at ho
  obtain ⟨point, _, _, ⟨coefficients, _, _, rfl, rfl⟩, rfl⟩ := ho
  exact ⟨accepted, rfl, reported, rfl⟩

/-- The two parts of a hosted prefix read their tables without changing the attached oracle. -/
private theorem prefix_keeps_data {shape : NativeShape} {shapes : List MemberShape}
    (native : NativePart bundle shape) (members : HostedMembers bundle shapes)
    (exit : ℕ) (claims : Fin (shape.claimCount + shapes.length) → F128) (data : bundle.Data)
    (tr : OracleTranscript (prefixProtocolSpec shape shapes exit)) :
    ((prefixProtocol native members exit claims).evalClaim data tr).2 = data := by
  obtain ⟨_, _, kept, _⟩ := SlotProofs.prefix_eval native native members members rfl exit
    claims data data tr
  exact congrArg (fun out => out.2.2) kept

variable (routing : Slots.NativeRouting ⟨view.logT⟩ bundle)
  (coverage : CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount)
  (input : Slots.Input ⟨view.logT⟩) (data : bundle.Data)

/-- The five folds in the prefix project to the slot output in the cycle router's order. -/
private theorem slot_projection (lanes : Fin 2 → F128)
    (result : PrefixOutput Slots.slotsShape (gatherShapes view.sourceCount))
    (folds : result.2.2.1 = Slots.nativeValues routing input data result.1) :
    ∃ slots : Slots.Output ⟨view.logT⟩, slots.input = input ∧
      (slots, data) ∈ Slots.outputLanguage routing ∧
      (⟨input, lanes, result⟩ : SlotRecord view).projectInput =
        ⟨slots.input.cyclePoint, slots.claims.slotPoint,
          fun index => slots.claims.folds (Cycles.memberCatalogueRouter index)⟩ := by
  let claims : Slots.SlotClaims :=
    ⟨lanes, result.2.1 (Fin.castAdd (gatherShapes view.sourceCount).length (0 : Fin 1)),
      result.1, fun router => result.2.2.1 (Slots.routerIndex router)⟩
  refine ⟨⟨input, claims⟩, rfl, ?_, ?_⟩
  · intro router
    change result.2.2.1 (Slots.routerIndex router) = routing.foldValue data input.cyclePoint
      result.1 router
    erw [folds, Slots.nativeValues_def]
    cases router <;> rfl
  · have order : ∀ i : Fin 5, Slots.routerIndex (Cycles.memberCatalogueRouter i) = i := by
      decide
    have same : (fun i => claims.folds (Cycles.memberCatalogueRouter i)) = result.2.2.1 := by
      funext i
      exact congrArg result.2.2.1 (order i)
    exact congrArg (fun f => (⟨input.cyclePoint, result.1, f⟩ : Cycles.Input view.admitted)) same.symm

-- Comparing the supported prefix run with its transcript traverses the seventeen slot rounds.
set_option maxHeartbeats 700000 in
/-- The joint prefix preserves the witness and supplies both inputs to the cycle host. -/
theorem gather_slots_complete (sums : routing.SumsToClaim) (terminal : routing.FinalValueMatches)
    (truth : (input, data) ∈ Slots.inputLanguage routing)
    (registered : (coverage, data) ∈ coverageOutputLanguage view) :
    ∀ o ∈ support ((slotsWithGather view routing coverage input).jointRunAux () data true),
      o.2.2 = some o.2.1.1 ∧ o.2.1.1.2 = data ∧
      (o.2.1.1.1.pending, data) ∈ pendingLanguage view
        (gatherWeight view.registration view.live coverage.membershipPoint coverage.coefficients) ∧
      ∃ slots : Slots.Output ⟨view.logT⟩, slots.input = input ∧
        (slots, data) ∈ Slots.outputLanguage routing ∧
        o.2.1.1.1.projectInput = ⟨slots.input.cyclePoint, slots.claims.slotPoint,
          fun index => slots.claims.folds (Cycles.memberCatalogueRouter index)⟩ := by
  intro o ho
  simp only [slotsWithGather, Choreo.jointRunAux_challenge, mem_support_bind_iff,
    Choreo.support_simulateQ_liftChalChallenge, mem_support_pure_iff] at ho
  obtain ⟨lanes, _, run, supported, rfl⟩ := ho
  let native := Slots.slotsNative routing input lanes
  let reg : RegisteredSlots view Slots.slotsShape := ⟨![Slots.slotClaim input lanes], coverage⟩
  let members := gatherMembers view reg.weights
  have initial : (reg.projectInput, data) ∈ hostInputLanguage native members := by
    refine (registered_slots_input_iff native view reg data).2.2.mpr ⟨registered, ?_⟩
    intro i
    change Fin 1 at i
    rw [Fin.eq_zero i]
    exact Slots.slotsNative_sums_to_claim _ _ routing sums terminal input data lanes truth
  have positive : 0 < view.sourceCount :=
    Nat.lt_of_le_of_lt (Nat.zero_le _) view.registration.adviceSource.isLt
  have terms := Slots.slotsNative_terms_agree _ _ routing terminal input lanes
  have complete := Reduce.Cycles.perfect_of_complete
    (slotsPrefix_complete native view reg.weights positive (by decide) terms)
  let prefixRun := slotsPrefixProtocol native view reg.weights reg.projectInput
  obtain ⟨mid, hm, last, hl, result⟩ := Choreo.support_jointRunAux_bindPath
    (p₂ := fun _ => OracleProtocolSpec.done) prefixRun _ () data true run supported
  obtain ⟨accepted, reported⟩ := complete (reg.projectInput, data) () initial mid hm
  have kept : mid.2.1.1.2 = data := by
    rw [Choreo.jointRunAux_claim_eq_evalClaim prefixRun () data true mid hm]
    exact prefix_keeps_data native members wordBits reg.projectInput data mid.1
  have valid : (mid.2.1.1.1, data) ∈ prefixOutputLanguage native members wordBits := by
    rw [← kept]
    exact reported
  obtain ⟨folds, _, pending⟩ :=
    (registered_slots_output_iff native view reg mid.2.1.1.1 data (by decide)).mp valid
  rw [accepted] at hl
  simp only [Choreo.withInputOracles, Choreo.jointRunAux_finish, mem_support_pure_iff] at hl
  subst last
  dsimp only
  rw [result]
  exact ⟨rfl, kept, pending, slot_projection view routing input data lanes _ folds⟩

end BinaryJoltQed.Piop.Composition
