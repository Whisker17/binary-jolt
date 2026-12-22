import BinaryJoltQed.Piop.Composition.Proofs.Reduction.BytecodeFinish
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.MatchedDelta
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ReportProjection

/-!
# Reports and registered store openings at the bytecode finish

The retained return supplies both the canonical address evidence and the
independent delta. The read address and crossing registration are already
fixed. Neither projection chooses a new transcript or adds a challenge.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.BytecodeFinish

open Interactive Interaction Verifier Verifier.Transcript
open Integer.Bridge (JoinHost)
open Router.Slots (Checked)
open CrossingRegistration (AddressReports StoreOpening register original_store_opening)
open CrossingRegistration.Placed (fixed)
open CrossingRegistration.ActualGather (Decoded Triple)

variable {a : Admitted} {f : Spec.Epoch1.PlacedHeader}
    {ht : f.logT = a.logT} {hr : f.logKRam = a.logKRam} {hw : f.widths = a.widths}
    {host : JoinHost a (Original.oracles f a ht)}
    (s : CycleSource host (Original.placement f a ht hr hw))
    (y : CycleResult host s.links (Original.placement f a ht hr hw))
    (c : MemoryClaims (geometry := portGeometry f) s.native (Original.table f a)
      ((Crossings.fromRouter y.after).sources s.records))

-- Specialize the store clause inside the same change of initial state.
private theorem checked_projection (off : f.placement.integer.isSome = false) (d : f.Sheets)
    {store : Prop}
    (project : (∀ (u : Decoded (Original.placement f a ht hr hw) .store) (coeff : Triple),
      host.registered.crossings =
        (register u.first (fixed (Original.placement f a ht hr hw)
          u.prog u.route) (u.selections coeff)).crossings →
      StoreOpening (Original.placement f a ht hr hw) d u.x u.sent) → store) :
    @Checked (Original.bundle f) .empty Unit (schedule s).spec ⟨(schedule s).uniform⟩
      ((batches s y c off).run (schedule s).spec (follows s y c off)) d
      ((CheckedPorts.BeforeCoefficients s y c d ∧ Retained s y c d) ∧
        AddressReports s y c d ∧
        BasePoint f ((Original.placement f a ht hr hw).bit d) (y.ports s.records c).shared.address ∧
        store)
      (fun _ _ => True) (combinedErrors s) := by
  let _ : Choreo.HasUniformChallenges (schedule s).spec := ⟨(schedule s).uniform⟩
  refine Checked.weaken (checked_bytecode_finish s y c off d) ?_ (fun _ _ ok => ok)
  intro root
  obtain ⟨out, points, canonical, delta⟩ := root.2.2
  obtain ⟨reports, base⟩ := reports_of_retained s y c off d root.1 root.2.1
    ⟨out, points, canonical, delta⟩
  refine ⟨root, reports, base, project ?_⟩
  intro u coeff registered
  exact original_store_opening s y c out.ports d u coeff registered delta

/-- The checked bytecode and final reduction protect the original root, the
native reports and the base tests at the returned read address. Every matching
store registration opens its unscaled fourth field on these same sheets.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify`,
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream` -/
theorem checked_bytecode_finish_reports (off : f.placement.integer.isSome = false) (d : f.Sheets) :
    @Checked (Original.bundle f) .empty Unit (schedule s).spec ⟨(schedule s).uniform⟩
      ((batches s y c off).run (schedule s).spec (follows s y c off)) d
      ((CheckedPorts.BeforeCoefficients s y c d ∧ Retained s y c d) ∧
        AddressReports s y c d ∧
        BasePoint f ((Original.placement f a ht hr hw).bit d) (y.ports s.records c).shared.address ∧
        ∀ (u : Decoded (Original.placement f a ht hr hw) .store) (coeff : Triple),
          host.registered.crossings =
            (register u.first (fixed (Original.placement f a ht hr hw)
              u.prog u.route) (u.selections coeff)).crossings →
          StoreOpening (Original.placement f a ht hr hw) d u.x u.sent)
      (fun _ _ => True) (combinedErrors s) :=
  checked_projection s y c off d id

open Straddle (Family ValueFields)
open CrossingRegistration (Point Message decode)
open CrossingRegistration.FinalGather (History)
open CrossingRegistration.ActualGather.NoM (outerSpec decoded selected)

/-- With a store alone or after a load, the selected host registers exactly the
decoded sample at the given triple. The opening therefore needs no registration
premise, including when the reservation has no live stores.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
theorem checked_selected_store_reports
    (base : Native (Original.oracles f a ht) (Original.placement f a ht hr hw))
    (route : Family → ℕ → ℕ) (history : History f .store)
    (d : f.Sheets) (tr : OracleTranscript (outerSpec a.logT))
    (x : Point f .store) (msg : Message .store) (sent : ValueFields F128)
    (ok : decode .store msg = some sent) (coeff : Triple) :
    let p := Original.placement f a ht hr hw
    let u := decoded base route history d tr x msg sent ok
    let plan := selected base route (u.selections coeff)
    ∀ (result : CycleResult plan.host plan.source.links p)
      (claims : MemoryClaims (geometry := portGeometry f) plan.source.native (Original.table f a)
        ((Crossings.fromRouter result.after).sources plan.source.records)),
      @Checked (Original.bundle f) .empty Unit (schedule plan.source).spec
        ⟨(schedule plan.source).uniform⟩
        ((batches plan.source result claims plan.absent).run (schedule plan.source).spec
          (follows plan.source result claims plan.absent)) d
        ((CheckedPorts.BeforeCoefficients plan.source result claims d ∧
          Retained plan.source result claims d) ∧
          AddressReports plan.source result claims d ∧
          BasePoint f (p.bit d) (result.ports plan.source.records claims).shared.address ∧
          StoreOpening p d x sent)
        (fun _ _ => True) (combinedErrors plan.source) := by
  intro p u plan result claims
  refine checked_projection plan.source result claims plan.absent d ?_
  intro openings
  exact openings u coeff rfl

end BinaryJoltQed.Piop.Composition.Epoch1.BytecodeFinish
