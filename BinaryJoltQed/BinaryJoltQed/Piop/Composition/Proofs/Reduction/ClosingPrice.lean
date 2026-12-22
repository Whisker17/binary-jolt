import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ReportedShares
import BinaryJoltQed.Piop.Ledger.Defs
import BinaryJoltQed.Piop.Router.Slots.Proofs.Virtual.Security

/-!
# One linear price for the closing gather and slot lanes

After the final crossing message passes its value check, the verifier draws
three gather coefficients and the two native lane coefficients. The prefix
requires both the native claim and the joint gather sum. A false native input
can be tested with the lanes for every fixed gather. Otherwise the gather
equation alone detects a nonzero discrepancy or a nonzero prior residual.

This local bound precedes the two slot multipliers. The store increment
remains a separate committed claim.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive OracleComp Verifier Verifier.Transcript
open Router.Slots (slotsNative)
open Router.Slots.Virtual
open scoped ENNReal
open private prefixClaims_iff lanes_with_gathers from
  BinaryJoltQed.Piop.Router.Slots.Proofs.Virtual.Security

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

private def closingCoordinates :
    (Fin 5 → F128) ≃ ((Fin 3 → F128) × (Fin 2 → F128)) where
  toFun z := (![z 0, z 1, z 2], ![z 3, z 4])
  invFun w := ![w.1 0, w.1 1, w.1 2, w.2 0, w.2 1]
  left_inv z := by
    funext i
    fin_cases i <;> rfl
  right_inv w := by
    apply Prod.ext <;> funext i <;> fin_cases i <;> rfl

private theorem gather_bound (prior : F128) (δ : Fin 3 → F128)
    (bad : prior ≠ 0 ∨ ∃ i, δ i ≠ 0) :
    Pr{let u ← $ᵗ (Fin 3 → F128)}[
      prior + (u 0 * δ 0 + (u 1 * δ 1 + u 2 * δ 2)) = 0] ≤
        (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  let d : Fin 4 → F128 := ![prior, δ 0, δ 1, δ 2]
  have nz : d ≠ 0 := by
    intro zero
    rcases bad with h | ⟨i, h⟩
    · exact h (congrFun zero 0)
    · apply h
      fin_cases i
      · exact congrFun zero 1
      · exact congrFun zero 2
      · exact congrFun zero 3
  rw [← one_div]
  refine le_trans ?_ (CoreDefinitions.prob_dotProduct_affineSpaceGenerator_eq_zero_le 3 d nz)
  refine prEvent_mono _ _ _ fun u h => ?_
  rw [dotProduct, Fin.sum_univ_succ, Fin.sum_univ_three]
  change 1 * prior + (u 0 * δ 0 + u 1 * δ 1 + u 2 * δ 2) = 0
  rw [one_mul, add_assoc (u 0 * δ 0)]
  exact h

private theorem joint_bound {B : OracleBundle} {domain : Router.Slots.TraceDomain}
    (routing : Router.Slots.NativeRouting domain B) (input : Router.Slots.Input domain)
    (data : B.Data) (sums : routing.SumsToClaim) (terms : routing.FinalValueMatches)
    (gs : (Fin 3 → F128) → List (RoutedGather B)) (prior : F128) (δ : Fin 3 → F128)
    (residuals : ∀ u, ((gs u).map fun g => g.residual domain.logT data).sum =
      prior + (u 0 * δ 0 + (u 1 * δ 1 + u 2 * δ 2)))
    (bad : prior ≠ 0 ∨ (∃ i, δ i ≠ 0) ∨ (input, data) ∉ Router.Slots.inputLanguage routing) :
    Pr{let w ← $ᵗ ((Fin 3 → F128) × (Fin 2 → F128))}[
      (prefixClaims input w.2 (gs w.1), data) ∈
        Hosted.hostInputLanguage (slotsNative routing input w.2)
          (jointMembers domain.logT (gs w.1))] ≤ (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  by_cases native : (input, data) ∈ Router.Slots.inputLanguage routing
  · have wrong : prior ≠ 0 ∨ ∃ i, δ i ≠ 0 :=
      bad.imp_right fun h => h.resolve_right (fun hn => hn native)
    apply SampleableType.prEvent_uniformSample_prod_le_of_forall_snd
    intro lanes
    refine le_trans ?_ (gather_bound prior δ wrong)
    refine prEvent_mono _ _ _ fun u h => ?_
    have joint := ((prefixClaims_iff routing (gs u) input lanes data).mp h).2
    exact (residuals u).symm.trans ((registeredSum_iff domain.logT (gs u) data).mp joint)
  · apply SampleableType.prEvent_uniformSample_prod_le_of_forall_fst
    intro u
    exact lanes_with_gathers routing sums terms (gs u) input data (fun h => native h.1)

/-- Fix the previous gathers, the decoded crossing response, the oracle data and
the native input before sampling all five coordinates. If the previous residual
is nonzero, a reported trace or RAM value is wrong, or the native input is false,
the probability that both prefix claims hold is at most one inverse field size.
`crates/binary-jolt-verifier/src/grinding/phase.rs::PhaseGroups::straddle_gather`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register`,
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_inputs` -/
theorem closing_gather_lanes_bound
    {a : Admitted} {B : OracleBundle} {view : Reduce.Cycles.TableView a B}
    (p : Placement view) (prog : Memory.Bytecode.NativeConfiguration a)
    (data : B.Data) (f : Straddle.Family) (x : Point p.frame f)
    (msg : Message f) (sent : Straddle.ValueFields F128)
    (checked : decode f msg = some sent)
    (pre : List (RoutedGather B))
    (routing : Router.Slots.NativeRouting ⟨a.logT⟩ B)
    (input : Router.Slots.Input ⟨a.logT⟩)
    (sums : routing.SumsToClaim) (terms : routing.FinalValueMatches) :
    let truth := Straddle.trueFields a.logT (shape p.frame f)
      (Placed.witness p prog data f) (records x) (theta x)
    let δ := sent.discrepancy truth
    let prior := (pre.map fun g => g.residual a.logT data).sum
    let gs := fun z : Fin 5 → F128 =>
      let sample : Sample p.frame f := ⟨x, msg, sent, checked, ![z 0, z 1, z 2]⟩
      let g := sample.gather (Placed.sources p prog data)
      pre ++ [g.gather, g.ram]
    let lanes := fun z : Fin 5 → F128 => ![z 3, z 4]
    (prior ≠ 0 ∨ (∃ i, δ i ≠ 0) ∨
      (input, data) ∉ Router.Slots.inputLanguage routing) →
    Pr{let z ← $ᵗ (Fin 5 → F128)}[
      (prefixClaims input (lanes z) (gs z), data) ∈
        Hosted.hostInputLanguage (slotsNative routing input (lanes z))
          (jointMembers a.logT (gs z))] ≤ Ledger.nodeError 1 := by
  intro truth δ prior gs lanes bad
  let extend := fun u : Fin 3 → F128 =>
    let sample : Sample p.frame f := ⟨x, msg, sent, checked, u⟩
    let g := sample.gather (Placed.sources p prog data)
    pre ++ [g.gather, g.ram]
  let event := fun w : (Fin 3 → F128) × (Fin 2 → F128) =>
    (prefixClaims input w.2 (extend w.1), data) ∈
      Hosted.hostInputLanguage (slotsNative routing input w.2) (jointMembers a.logT (extend w.1))
  change Pr{let z ← $ᵗ (Fin 5 → F128)}[event (closingCoordinates z)] ≤
    ((1 : ℕ) : ℝ≥0∞) / (Fintype.card F128 : ℝ≥0∞)
  rw [SampleableType.prEvent_uniformSample_equiv closingCoordinates event, Nat.cast_one, one_div]
  refine joint_bound routing input data sums terms extend prior δ ?_ bad
  intro u
  let sample : Sample p.frame f := ⟨x, msg, sent, checked, u⟩
  have shares := reported_shares p prog data sample
  simp only [extend, List.map_append, List.sum_append, List.map_cons, List.map_nil,
    List.sum_cons, List.sum_nil, add_zero]
  exact congrArg (fun t : F128 => prior + t)
    (congrArg₂ (fun a b : F128 => a + b) shares.1 shares.2.1)

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
