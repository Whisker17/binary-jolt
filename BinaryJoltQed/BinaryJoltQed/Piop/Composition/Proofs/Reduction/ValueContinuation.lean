import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.BaseRestriction
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.BytecodeFinish
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.WriterLink

/-!
# The value continuation on the original sheets without an integer reservation

The read return fixes the RAM address and fourth cycle point before the value
draws. Each value return extends that same record for bytecode and the final
opening. The late equations supply the base restriction at the completed point.
Decoding the occupied ranks, including inactive store padding, remains a premise.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.ValueContinuation

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Memory
open Integer.Bridge (JoinHost)
open Router.Slots (Checked Errors)
open Reduce.Cycles (CanonicalClaimsHold)
open Memory.Bytecode.HostComposition (errors)
open private CrossingRegistration.memoryMoves from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

variable {a : Admitted} {f : Spec.Epoch1.PlacedHeader}
    {ht : f.logT = a.logT} {hr : f.logKRam = a.logKRam} {hw : f.widths = a.widths}
    {host : JoinHost a (Original.oracles f a ht)}
    (s : CycleSource host (Original.placement f a ht hr hw))
    (y : CycleResult host s.links (Original.placement f a ht hr hw))
    (off : f.placement.integer.isSome = false)

/-- Pass the native projection to value and keep the full read for the joint host. -/
def batches (out : Read.ConfiguredOutput (readConfig s.native)
    (readPlan (portGeometry f)).toPortPlan) : Batches (Original.bundle f) :=
  let g := portGeometry f
  let src := (Crossings.fromRouter y.after).sources s.records
  let reads := y.reads s.native
  let v := valueView (geometry := g) s.native (Original.table f a) src reads
  Batches.applyBatch (Value.recordProtocol _ v)
    (Read.ConfiguredOutput.native (readPlan g).toPortPlan out)
    (PhaseMap.hosted .memoryValue 2) fun u =>
      BytecodeFinish.batches s y
        ⟨reads, slotTarget g y.fields, slotTarget_present g y.fields, out, u.2⟩ off

/-- The number of writers depends on the reservation, even for an idle store. -/
def schedule : Moves :=
  let plan := (readPlan (portGeometry f)).toPortPlan
  (Moves.batch (Value.valueEvaluationProtocolSpec a.logT (Read.writerCount plan))).followedBy
    (BytecodeFinish.schedule s)

/-- Charge value once before the bytecode, reduction and opening errors. -/
def combinedErrors : Errors (schedule s).spec :=
  errors (Value.valueEvaluationRoundError a.logT
    (Read.writerCount (readPlan (portGeometry f)).toPortPlan)) (BytecodeFinish.combinedErrors s)

/-- The same schedule fits every return, without any condition on the checks. -/
theorem follows (out : Read.ConfiguredOutput (readConfig s.native)
    (readPlan (portGeometry f)).toPortPlan) :
    (batches s y off out).Follows (schedule s).spec :=
  ⟨(BytecodeFinish.schedule s).spec, rfl, fun _ => BytecodeFinish.follows s y _ off⟩

/-- The continuation is exactly the child of the original read, including its phase map.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
theorem withoutInteger_eq :
    let g := portGeometry f
    let src := (Crossings.fromRouter y.after).sources s.records
    withoutInteger s off (Original.access f a) y =
      Batches.applyBatch (Read.Epoch1.readProtocol (readConfig s.native) (Original.bundle f)
        s.trace (readPlan g) (readHooks (geometry := g) s.native src))
        ((y.reads s.native).toInput, slotTarget g y.fields) (PhaseMap.hosted .memoryRead 3)
        (batches s y off) := by
  rfl

/-- The read followed by this child fits the existing no-integer memory window. -/
theorem withoutInteger_follows :
    (withoutInteger s off (Original.access f a) y).Follows
      (CrossingRegistration.memoryMoves (oracles := Original.oracles f a ht) s.native
        (Original.placement f a ht hr hw)).spec := by
  rw [withoutInteger_eq s y off]
  exact ⟨(schedule s).spec, rfl, follows s y off⟩

set_option maxHeartbeats 600000 in
private theorem checked_tail
    (m : MemoryClaims (geometry := portGeometry f) s.native (Original.table f a)
      ((Crossings.fromRouter y.after).sources s.records))
    (d : f.Sheets) {e : f.Sheets} (same : e = d) :
    let r := Read.ConfiguredOutput.native (readPlan (portGeometry f)).toPortPlan m.read
    let tail := BytecodeFinish.schedule s
    @Checked (Original.bundle f) .empty Unit tail.spec ⟨tail.uniform⟩
      ((BytecodeFinish.batches s y m off).run tail.spec (BytecodeFinish.follows s y m off)) e
      (CheckedPorts.BeforeCoefficients s y m d ∧
        (∃ out, CanonicalClaimsHold (s.nativeInput y m out) (fieldTable (s.trace d))) ∧
        BaseRestriction f ((Original.placement f a ht hr hw).bit d)
          (List.ofFn (Fin.append r.aRam r.r₄)))
      (fun _ _ => True) (BytecodeFinish.combinedErrors s) := by
  subst e
  intro r tail
  let _ : Choreo.HasUniformChallenges tail.spec := ⟨tail.uniform⟩
  refine Router.Slots.Checked.weaken (BytecodeFinish.checked_bytecode_finish s y m off d)
    ?_ (fun _ _ ok => ok)
  intro h
  have point := @BaseRestriction.of_late a (Original.oracles f a ht) host s.links
    (Original.table f a) (Original.placement f a ht hr hw) s.native
    ((Original.placement f a ht hr hw).bit d) y s.records m h.1.2
  exact ⟨h.1, BytecodeFinish.retained_canonical s y m d h.2, point⟩

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
/-- The full checked continuation at the evaluated read, with the datum equality,
seven values, ordered endpoints and final restriction required by the read certificate.
Only the returned address is tested here. Carrying the restriction back through
the read rounds is a separate step.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::from_upstream_with_evaluators`,
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::from_upstream` -/
theorem checked_value_continuation (d : f.Sheets) (dec : CrossingRegistration.Decode s d)
    (trRead : OracleTranscript (Read.configuredProtocolSpec
      (readPlan (portGeometry f)).toPortPlan a.logKRam a.logT)) :
    let g := portGeometry f
    let plan := (readPlan g).toPortPlan
    let src := (Crossings.fromRouter y.after).sources s.records
    let hooks := readHooks (geometry := g) s.native src
    let input := (y.reads s.native).toInput
    let target := slotTarget g y.fields
    let rd := (Read.Epoch1.readProtocol (readConfig s.native) (Original.bundle f)
      s.trace (readPlan g) hooks (input, target)).eval d trRead
    let r := Read.ConfiguredOutput.native plan rd.2.1
    let report := Composition.MemoryClaims.portReport (config := readConfig s.native) plan rd.2.1
    @Checked (Original.bundle f) .empty Unit (schedule s).spec ⟨(schedule s).uniform⟩
      ((batches s y off rd.2.1).run (schedule s).spec (follows s y off rd.2.1)) rd.2.2
      (rd.2.2 = d ∧
        r.values = Read.portTrueValues (readConfig s.native) hooks (s.trace d) d
          input.p r.γp r.aRam r.r₄ ∧
        report.endpoints = Read.portEndpoints (readConfig s.native) hooks d
          input.p report.draws r.aRam r.r₄ ∧
        BaseRestriction f ((Original.placement f a ht hr hw).bit d)
          (List.ofFn (Fin.append r.aRam r.r₄)))
      (fun _ _ => True) (combinedErrors s) := by
  intro g plan src hooks input target rd r report
  let _ : Choreo.HasUniformChallenges (BytecodeFinish.schedule s).spec :=
    ⟨(BytecodeFinish.schedule s).uniform⟩
  let fixed := BaseRestriction f ((Original.placement f a ht hr hw).bit d)
    (List.ofFn (Fin.append r.aRam r.r₄))
  have stable : rd.2.2 = d :=
    EpochReadChecked.read_stable (readConfig s.native) (Original.bundle f) s.trace
      (readPlan g) hooks input target d trRead
  have bind := WriterLink.checked_value_bind s y d trRead fixed
    (q := (BytecodeFinish.schedule s).spec) (fun m => BytecodeFinish.batches s y m off)
    (fun m => BytecodeFinish.follows s y m off) (BytecodeFinish.combinedErrors s)
    (Original.binary f a d) dec
  let _ : Choreo.HasUniformChallenges (schedule s).spec := ⟨(schedule s).uniform⟩
  refine Router.Slots.Checked.weaken (p := (schedule s).spec) (bind ?_ (follows s y off rd.2.1))
    (fun h => ⟨stable, h⟩) (fun _ _ ok => ok)
  intro tr result m _passed _kept same
  exact checked_tail s y off m d same

end BinaryJoltQed.Piop.Composition.Epoch1.ValueContinuation
