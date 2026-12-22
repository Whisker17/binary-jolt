import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.BadCycle
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.BytecodeFinish

/-!
# Closing the failed cycle branch on the original sheets

The read and value returns fix the port input before the bytecode coefficients.
The checked finish protects every late vector at that input. Its projection
supplies the continuation of the cycle failure tree at the same price.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Interaction Verifier
open Integer.Bridge (JoinHost)
open Router.Slots (Checked)
open Reduce.Ports.Epoch1 (placedRows)
open BinaryDraws (price)

variable {a : Admitted} {f : Spec.Epoch1.PlacedHeader}
    {ht : f.logT = a.logT} {hr : f.logKRam = a.logKRam} {hw : f.widths = a.widths}

namespace BadCycle

variable {host : JoinHost a (Original.oracles f a ht)}
    (s : CycleSource host (Original.placement f a ht hr hw))
    (off : f.placement.integer.isSome = false)
    (y : CycleResult host s.links (Original.placement f a ht hr hw))

private theorem checked_late
    (claims : MemoryClaims (geometry := portGeometry f) s.native (Original.table f a)
      ((Crossings.fromRouter y.after).sources s.records)) (d : f.Sheets) :
    @Checked (Original.bundle f) .empty Unit (BytecodeFinish.schedule s).spec
      ⟨(BytecodeFinish.schedule s).uniform⟩
      ((BytecodeFinish.batches s y claims off).run (BytecodeFinish.schedule s).spec
        (BytecodeFinish.follows s y claims off)) d
      (CycleSlice.AllLate (y.ports s.records claims)
        (placedRows f ((Original.placement f a ht hr hw).bit d)))
      (fun _ _ => True) (BytecodeFinish.combinedErrors s) := by
  let _ : Choreo.HasUniformChallenges (BytecodeFinish.schedule s).spec :=
    ⟨(BytecodeFinish.schedule s).uniform⟩
  exact Router.Slots.Checked.weaken (BytecodeFinish.checked_bytecode_finish s y claims off d)
    (fun h => h.1.2) (fun _ _ h => h)

/-- The value protocol uses the native projection of the returned read on
the returned sheets. Its claims fix the earlier points for every late draw.
The projection needs no semantic read or value hypothesis.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
theorem at_memory_original (d : f.Sheets) :
    AtMemory s off (Original.access f a) y d (BytecodeFinish.combinedErrors s) := by
  unfold AtMemory
  intro g plan sources reads target trRead trValue rd values claims
    _readOk _readData _valueOk _valueData
  exact checked_late s off y claims d

end BadCycle

namespace CrossingRegistration

open private cycleMoves memoryMoves from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

/-- For invalid committed cycle indicators use the failure tree in place of
the ordinary cycle tree. The row list starts at memory read. Only the price
after the read and value windows must agree with the checked finish.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`,
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
theorem bad_cycle_staged_original
    (plan : Native (Original.oracles f a ht) (Original.placement f a ht hr hw))
    (stmt : plan.host.Statement) (d : f.Sheets)
    (bad : ¬ BadCycle.Valid (Original.placement f a ht hr hw) d)
    (rows : List (ℕ × Ledger.Epoch1.Node))
    (aligned : price (s := (BadCycle.remaining plan.source).spec)
      ((rows.drop (3 + (a.logKRam + a.logT))).drop (2 + a.logT)) =
        BytecodeFinish.combinedErrors plan.source) :
    let access := Original.access f a
    let rest := withoutInteger plan.source plan.absent access
    let suffix := memoryMoves (oracles := Original.oracles f a ht) plan.program
      (Original.placement f a ht hr hw)
    let tail := (cycleMoves a.logT (families f)).followedBy suffix
    let prices := native_staged_prices plan rows plan rfl access
    letI : Choreo.HasUniformChallenges tail.spec := ⟨tail.uniform⟩
    Checked ((plan.source.staged stmt rest).run tail.spec (prices.2.1 stmt)) d False
      (fun _ _ => True) (price (cycleRows (checkedCycleEvents plan.cycleProjection) ++ rows)) := by
  intro access rest suffix tail prices
  refine bad_cycle_staged plan stmt access d bad rows ?_
  intro tr r y _passed _kept _coverage _ram
  exact (congrArg (BadCycle.AtMemory plan.source plan.absent access y d) aligned).mpr
    (BadCycle.at_memory_original plan.source plan.absent y d)

end CrossingRegistration

end BinaryJoltQed.Piop.Composition.Epoch1
