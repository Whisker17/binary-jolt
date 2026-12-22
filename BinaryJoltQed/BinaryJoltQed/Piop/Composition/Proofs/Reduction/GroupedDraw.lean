import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ClosingPrice

/-!
# A checked draw for the closing gather and slot lanes

The history through the decoded response fixes the native input, earlier gathers and
oracle data. The grouped challenge ends before the slot mix. Its children retain all
continuation checks and the same output predicate. This certificate gives no separate
bound at the intermediate history after only the three gather coefficients.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction OracleComp PFunctor FreeM Verifier Verifier.Transcript
open Router.Slots (Checked Errors slotsNative)
open Router.Slots.Virtual (RoutedGather prefixClaims jointMembers)

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

/-- The parent requires the native triple, zero aggregate residual on the earlier
gathers and zero trace, low and high discrepancies. The store increment remains a
separate committed claim. One field share covers the transition to the hosted claims.
`crates/binary-jolt-verifier/src/grinding/phase.rs::PhaseGroups::straddle_gather`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register`,
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_inputs` -/
theorem closing_checked
    {a : Admitted} {B : OracleBundle} {view : Reduce.Cycles.TableView a B}
    (p : Placement view) (prog : Memory.Bytecode.NativeConfiguration a)
    (data : B.Data) (f : Straddle.Family) (x : Point p.frame f)
    (msg : Message f) (sent : Straddle.ValueFields F128)
    (checked : decode f msg = some sent)
    (pre : List (RoutedGather B))
    (routing : Router.Slots.NativeRouting ⟨a.logT⟩ B)
    (input : Router.Slots.Input ⟨a.logT⟩)
    (sums : routing.SumsToClaim) (terms : routing.FinalValueMatches)
    {out : OracleBundle} {Result : Type} {tail : OracleProtocolSpec}
    [Choreo.HasUniformChallenges tail]
    {k : (Fin 5 → F128) → Script B out Result tail}
    {post : Result → out.Data → Prop}
    {err : Errors (OracleProtocolSpec.challenge (Fin 5 → F128) tail)}
    (price : err ⟨.inl ⟨⟩, rfl⟩ = Ledger.nodeError 1) :
    let truth := Straddle.trueFields a.logT (shape p.frame f)
      (Placed.witness p prog data f) (records x) (theta x)
    let δ := sent.discrepancy truth
    let prior := (pre.map fun g => g.residual a.logT data).sum
    let gs := fun z : Fin 5 → F128 =>
      let sample : Sample p.frame f := ⟨x, msg, sent, checked, ![z 0, z 1, z 2]⟩
      let g := sample.gather (Placed.sources p prog data)
      pre ++ [g.gather, g.ram]
    let lanes := fun z : Fin 5 → F128 => ![z 3, z 4]
    let Q := fun z : Fin 5 → F128 =>
      (prefixClaims input (lanes z) (gs z), data) ∈
        Hosted.hostInputLanguage (slotsNative routing input (lanes z))
          (jointMembers a.logT (gs z))
    (∀ z, Checked (k z) data (Q z) post (errChild oracleRoles err z)) →
      Checked (.challenge (Fin 5 → F128) k) data
        ((input, data) ∈ Router.Slots.inputLanguage routing ∧ prior = 0 ∧ δ = 0) post err := by
  intro truth δ prior gs lanes Q children
  refine Router.Slots.Checked.draw Q ?_ children
  intro bad
  have failure : prior ≠ 0 ∨ (∃ i, δ i ≠ 0) ∨ (input, data) ∉ Router.Slots.inputLanguage routing := by
    by_cases h : prior = 0
    · by_cases native : (input, data) ∈ Router.Slots.inputLanguage routing
      · have wrong : δ ≠ 0 := fun same => bad ⟨native, h, same⟩
        exact .inr (.inl (Function.ne_iff.mp wrong))
      · exact .inr (.inr native)
    · exact .inl h
  exact (closing_gather_lanes_bound p prog data f x msg sent checked pre routing input
    sums terms failure).trans_eq price.symm

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
