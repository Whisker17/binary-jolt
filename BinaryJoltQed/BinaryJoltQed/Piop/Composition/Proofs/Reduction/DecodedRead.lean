import BinaryJoltQed.Piop.Composition.Proofs.Reduction.GuardBases
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ReadBase
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ValueContinuation

/-!
# The occupied read through the original opening

On decoded sheets the value continuation protects the read reports and the
restriction at the returned RAM address together. The read bind takes that
restriction back to the empty prefix at the existing memory prices.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.DecodedRead

open Interactive Interaction Verifier Verifier.Transcript
open Memory
open Memory.Read (readFieldTable)
open Router.Slots (Checked)
open Constraints.Run (ListsProgram laneRow)
open Constraints.Run.Epoch1 (laneBase LaneRowsHold)
open Protocol (laneParts)
open Straddle (TableKeyLinkAt linkCycleOf)
open Rv64i (Program)
open Spec.Epoch1 (PlacedHeader)
open Reduce.Ports (occupiedFamilies)

variable {a : Admitted} {frame : PlacedHeader} {time : frame.logT = a.logT}
    {ram : frame.logKRam = a.logKRam} {widths : frame.widths = a.widths}
    (plan : Native (Original.oracles frame a time) (Original.placement frame a time ram widths))
    (y : CycleResult plan.host plan.source.links (Original.placement frame a time ram widths))
    (d : frame.Sheets)

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
/-- The evaluated child already protects datum preservation. The read bind
supplies that equality itself and needs the remaining three conjuncts. -/
private theorem at_value (dec : CrossingRegistration.Decode plan.source d) :
    letI : Choreo.HasUniformChallenges (BytecodeFinish.schedule plan.source).spec :=
      ⟨(BytecodeFinish.schedule plan.source).uniform⟩
    ReadBase.AtValue plan y d (q := (BytecodeFinish.schedule plan.source).spec)
      (fun m => BytecodeFinish.batches plan.source y m plan.absent)
      (BytecodeFinish.combinedErrors plan.source) := by
  refine fun trRead _passed _same _point _follows => ?_
  let _ : Choreo.HasUniformChallenges (ValueContinuation.schedule plan.source).spec :=
    ⟨(ValueContinuation.schedule plan.source).uniform⟩
  have child := ValueContinuation.checked_value_continuation plan.source y plan.absent d dec trRead
  exact Checked.weaken (p := (ValueContinuation.schedule plan.source).spec) child
    (fun facts => facts.2) (fun _ _ ok => ok)

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
/-- The actual no-integer suffix protects the configured read input and all
base tests on the same original sheets. Decoding, including inactive store
increments, must be established independently of this certificate.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify`,
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::from_upstream` -/
theorem checked_read_suffix {prog : Program}
    (listed : ListsProgram plan.program.configuration prog a.lowestAddress.toBitVec plan.program.pub)
    (occupied : occupiedFamilies (portGeometry frame) ≠ [])
    (dec : CrossingRegistration.Decode plan.source d) :
    let B := (Original.oracles frame a time).trace d
    let tables := frame.decodeTable d
    let rows := (tables .load).live ++ (tables .store).live
    let cfg := plan.program.configuration
    let keys := fun i : ℕ =>
      let j : Fin (2 ^ a.logT) := Fin.ofNat _ i
      (linkCycleOf cfg (laneRow cfg B a.widths plan.program.pub j)
        (laneBase rows B a.widths plan.program.pub j) (laneParts B a.widths j)).key
    let g := portGeometry frame
    let ports := (readPlan g).toPortPlan
    let c := readConfig plan.program
    let src := (Crossings.fromRouter y.after).sources plan.source.records
    let hooks := readHooks (geometry := g) plan.program src
    let input := (y.reads plan.program).toInput
    let target := slotTarget g y.fields
    let suffix := withoutInteger plan.source plan.absent (Original.access frame a) y
    let window := GuardBases.schedule plan.source
    Protocol.ChunksOneHot a.widths (readFieldTable B) →
    LaneRowsHold cfg a.widths (readFieldTable B) rows plan.program.pub a.lowestAddress.toBitVec →
    (∀ f ∈ occupiedFamilies g, 0 < (tables f).census.live →
      ∀ α b u, TableKeyLinkAt a.logT (tables f) keys α b u) →
    suffix.Follows window.spec ∧
    ∀ h : suffix.Follows window.spec,
      @Checked (Original.bundle frame) .empty Unit window.spec ⟨window.uniform⟩
        (suffix.run window.spec h) d
        (((EpochReadChecked.configuredClaims c input target ports, d) ∈
          Read.configuredInputLanguage c (Original.bundle frame) plan.source.trace ports hooks) ∧
          ∀ x, BasePoint frame ((Original.placement frame a time ram widths).bit d) x)
        (fun _ _ => True) (GuardBases.prices plan.source) := by
  intro B tables rows cfg keys g ports c src hooks input target suffix window chunks lanes origin
  let _ : Choreo.HasUniformChallenges (BytecodeFinish.schedule plan.source).spec :=
    ⟨(BytecodeFinish.schedule plan.source).uniform⟩
  have bound := ReadBase.checked_read_bind plan y d (q := (BytecodeFinish.schedule plan.source).spec)
    (fun m => BytecodeFinish.batches plan.source y m plan.absent)
    (BytecodeFinish.combinedErrors plan.source)
    (fun m => BytecodeFinish.follows plan.source y m plan.absent)
    listed occupied chunks lanes origin (at_value plan y d dec)
  exact bound

end BinaryJoltQed.Piop.Composition.Epoch1.DecodedRead
