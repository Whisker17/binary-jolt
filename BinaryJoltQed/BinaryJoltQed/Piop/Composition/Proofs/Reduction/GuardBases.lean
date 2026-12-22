import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.BaseRestriction
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.BytecodeFinish
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.EpochReadChecked

/-!
# Protecting all RAM base tests through the original memory batches

Fix the original sheets and the cycle return before any read challenge. The
read rounds restrict the possible addresses. The value batch carries just the
test at the returned point, which the bytecode and opening tree supplies from
its late equations. This branch requires no interpretation of the read reports.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.GuardBases

open Interactive Interaction PFunctor FreeM Verifier
open Router.Slots (Checked Errors)
open Integer.Bridge (JoinHost)
open Memory
open Memory.Bytecode.HostComposition (errors)
open private CrossingRegistration.checked_step from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.StagedBind
open private CrossingRegistration.memoryMoves CrossingRegistration.memory_follows_all from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

variable {a : Admitted} {f : Spec.Epoch1.PlacedHeader}
    {ht : f.logT = a.logT} {hr : f.logKRam = a.logKRam} {hw : f.widths = a.widths}
    {host : JoinHost a (Original.oracles f a ht)}
    (s : CycleSource host (Original.placement f a ht hr hw))
    (y : CycleResult host s.links (Original.placement f a ht hr hw))
    (off : f.placement.integer.isSome = false)

/-- The existing memory schedule, including the original opening. -/
def schedule : Moves :=
  CrossingRegistration.memoryMoves (oracles := Original.oracles f a ht) s.native
    (Original.placement f a ht hr hw)

theorem follows :
    (withoutInteger s off (Original.access f a) y).Follows (schedule s).spec :=
  CrossingRegistration.memory_follows_all s off (Original.access f a) y

/-- Local node prices. The base restriction shares the configured read rounds. -/
def prices : Errors (schedule s).spec :=
  let plan := (readPlan (portGeometry f)).toPortPlan
  errors (Read.configuredRoundError plan a.logKRam a.logT)
    (errors (Value.valueEvaluationRoundError a.logT (Read.writerCount plan))
      (BytecodeFinish.combinedErrors s))

private def AtRead (d : f.Sheets)
    (u : Read.ConfiguredOutput (readConfig s.native) (readPlan (portGeometry f)).toPortPlan) :
    Prop :=
  let r := Read.ConfiguredOutput.native (readPlan (portGeometry f)).toPortPlan u
  BaseRestriction f ((Original.placement f a ht hr hw).bit d)
    (List.ofFn (Fin.append r.aRam r.r₄))

set_option maxHeartbeats 800000 in
/-- Project the protected late equations at the claims supplied to this very
continuation. Only the address from their read component is needed. -/
private theorem checked_slice
    (claims : MemoryClaims (geometry := portGeometry f) s.native (Original.table f a)
      ((Crossings.fromRouter y.after).sources s.records)) (d : f.Sheets) :
    @Checked (Original.bundle f) .empty Unit (BytecodeFinish.schedule s).spec
      ⟨(BytecodeFinish.schedule s).uniform⟩
      ((BytecodeFinish.batches s y claims off).run (BytecodeFinish.schedule s).spec
        (BytecodeFinish.follows s y claims off)) d
      (AtRead s d claims.read) (fun _ _ => True) (BytecodeFinish.combinedErrors s) := by
  let _ : Choreo.HasUniformChallenges (BytecodeFinish.schedule s).spec :=
    ⟨(BytecodeFinish.schedule s).uniform⟩
  refine Router.Slots.Checked.weaken
    (BytecodeFinish.checked_bytecode_finish s y claims off d) ?_ (fun _ _ h => h)
  intro protectedClaims
  have late := protectedClaims.1.2
  have restricted := BaseRestriction.of_late (admitted := a) (oracles := Original.oracles f a ht)
    (host := host) (links := s.links) (view := Original.table f a)
    (placement := Original.placement f a ht hr hw) (native := s.native)
    (data := (Original.placement f a ht hr hw).bit d) y s.records claims late
  exact restricted

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1200000 in
/-- The empty read prefix protects all addresses, even on malformed tables.
Both continuations use the evaluated return and run only under passing guards.
The schedule has no integer reservation. No positive live count is required.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports_stream` -/
theorem checked_bases (d : f.Sheets) :
    @Checked (Original.bundle f) .empty Unit (schedule s).spec ⟨(schedule s).uniform⟩
      ((withoutInteger s off (Original.access f a) y).run (schedule s).spec (follows s y off)) d
      (∀ address, BasePoint f ((Original.placement f a ht hr hw).bit d) address)
      (fun _ _ => True) (prices s) := by
  let _ : Choreo.HasUniformChallenges (schedule s).spec := ⟨(schedule s).uniform⟩
  let tail := BytecodeFinish.schedule s
  let _ : Choreo.HasUniformChallenges tail.spec := ⟨tail.uniform⟩
  let g := portGeometry f
  let plan := (readPlan g).toPortPlan
  let sources := (Crossings.fromRouter y.after).sources s.records
  let reads := y.reads s.native
  let target := slotTarget g y.fields
  let hooks := readHooks (geometry := g) s.native sources
  let read := Read.Epoch1.readProtocol (readConfig s.native) (Original.bundle f) s.trace
    (readPlan g) hooks (reads.toInput, target)
  let view := valueView (geometry := g) s.native (Original.table f a) sources reads
  let value := fun u : Read.ConfiguredOutput (readConfig s.native) plan =>
    Value.recordProtocol _ view (Read.ConfiguredOutput.native plan u)
  let claim := fun (u : Read.ConfiguredOutput (readConfig s.native) plan)
      (z : Read.ReadOutput (readConfig s.native) ×
        Value.ValueClaims (valueTables (geometry := g) s.native (Original.table f a) sources)) =>
    (⟨reads, target, slotTarget_present g y.fields, u, z.2⟩ :
      MemoryClaims (geometry := g) s.native (Original.table f a) sources)
  let rest := fun u => Batches.step (value u) (PhaseMap.hosted .memoryValue 2)
    (fun z => BytecodeFinish.batches s y (claim u z) off)
  let q := FreeM.append (Value.valueEvaluationProtocolSpec a.logT
    (Read.writerCount plan)) fun _ => tail.spec
  have runs : ∀ u, (rest u).Follows q := fun u =>
    ⟨tail.spec, rfl, fun z => BytecodeFinish.follows s y (claim u z) off⟩
  let readCost := Read.configuredRoundError plan a.logKRam a.logT
  let valueCost := Value.valueEvaluationRoundError a.logT (Read.writerCount plan)
  let lastCost := BytecodeFinish.combinedErrors s
  let bits := (Original.placement f a ht hr hw).bit d
  have first := EpochReadChecked.checked_restriction (readConfig s.native) (Original.bundle f)
    s.trace (readPlan g) hooks reads.toInput target d (BaseRestriction.carries f bits)
  refine CrossingRegistration.checked_step (q := q) (schedule := (schedule s).spec)
    read (PhaseMap.hosted .memoryRead 3) rest runs (follows s y off) d
    (mid := fun u _ => AtRead s d u) (err := readCost)
    (errors valueCost lastCost) (prices s) (fun _ => rfl) ?_ ?_
  · exact first.weaken (BaseRestriction.initial (frame := f) (bits := bits)).mp
      (fun _ _ h => h)
  intro trRead rd _readOk
  have kept : rd.2.2 = d := EpochReadChecked.read_stable (readConfig s.native)
    (Original.bundle f) s.trace (readPlan g) hooks reads.toInput target d trRead
  let r := Read.ConfiguredOutput.native plan rd.2.1
  have carry := RecordValueChecked.checked_carry g s.native (Original.table f a)
    sources reads r rd.2.2 (AtRead s d rd.2.1)
  refine CrossingRegistration.checked_step (q := tail.spec) (schedule := q)
    (value rd.2.1) (PhaseMap.hosted .memoryValue 2)
    (fun z => BytecodeFinish.batches s y (claim rd.2.1 z) off)
    (fun z => BytecodeFinish.follows s y (claim rd.2.1 z) off)
    (runs rd.2.1) rd.2.2 (mid := fun _ _ => AtRead s d rd.2.1)
    (err := valueCost) lastCost (errors valueCost lastCost) (fun _ => rfl) carry ?_
  intro trValue vals _valueOk
  have same : vals.2.2 = d := (RecordValueChecked.kept _ view r rd.2.2 trValue).2.trans kept
  rw [same]
  exact checked_slice s y off (claim rd.2.1 vals.2.1) d

end BinaryJoltQed.Piop.Composition.Epoch1.GuardBases
