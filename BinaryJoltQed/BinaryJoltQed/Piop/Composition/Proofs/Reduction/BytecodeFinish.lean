import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Digits
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CheckedPorts
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.OriginalFinishChecked
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PacketClaims
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RecordValueChecked
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.StagedBind
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

/-!
# The checked bytecode batch and final opening on the original sheets

With no integer reservation, the final reduction takes its address and packet
from the same bytecode return. Its canonical claims protect the address and
sampled mirrors. Its tensors protect the occupied fields and the independent
store increment. The earlier memory claims stay fixed through both batches.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.BytecodeFinish

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Router.Slots (Checked Errors)
open Integer.Bridge (JoinHost)
open Memory
open Memory.Bytecode.HostComposition (errors)
open Reduce.Cycles (CanonicalClaimsHold foldOf pointOf sheetZero)
open Reduce.Ports (occupiedFamilies)
open Reduce.Ports.Epoch1 (placedRows PortOutput)
open PacketClaims (Added Canonical Delta)
open CrossingRegistration (checked_finish_original placedFinishErrors)
open private CrossingRegistration.checked_step from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.StagedBind
open private CrossingRegistration.bytecodeMoves CrossingRegistration.finishMoves
  CrossingRegistration.finish_follows from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule
open private Configured.digit_bc from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Digits
open private Memory.Bytecode.folds_at from BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Configured
open private RecordValueChecked.unpack from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.RecordValueChecked

variable {a : Admitted} {f : Spec.Epoch1.PlacedHeader}
    {ht : f.logT = a.logT} {hr : f.logKRam = a.logKRam} {hw : f.widths = a.widths}
    {host : JoinHost a (Original.oracles f a ht)}
    (s : CycleSource host (Original.placement f a ht hr hw))
    (y : CycleResult host s.links (Original.placement f a ht hr hw))
    (claims : MemoryClaims (geometry := portGeometry f) s.native (Original.table f a)
      ((Crossings.fromRouter y.after).sources s.records))

include y in
private theorem rows (d : f.Sheets) :
    (fun j => sheetZero ((Original.table f a).traceRow d j)) = fieldTable (s.trace d) :=
  RecordValueChecked.same_trace s y d (Original.binary f a d)

private theorem folds (address : Bytecode.ConfiguredOutput a s.native (bytecodeOccupancy f)) :
    foldOf (s.nativeInput y claims address) = Bytecode.configuredFoldsAt a s.native
      (bytecodeOccupancy f) address.points address.coefficients address.aBc := by
  rw [Memory.Bytecode.folds_at]
  funext group
  cases group <;> simp only [foldOf, CycleSource.nativeInput, bytecodeFolds,
    Vector.getElem_ofFn] <;> rfl

set_option maxHeartbeats 600000 in
/-- The address input of the final reduction uses the five configured folds.
Only the bytecode chunks of the sampled mirror equations are needed here. -/
theorem canonical_address (address : Bytecode.ConfiguredOutput a s.native (bytecodeOccupancy f))
    (d : f.Sheets) (points : address.points = (s.bytecode y claims).base.points)
    (evidence : Canonical (Original.table f a) (s.nativeInput y claims address) d) :
    (address, s.trace d) ∈ Bytecode.configuredOutputLanguage a s.native (bytecodeOccupancy f) := by
  obtain ⟨canonical, mirrors⟩ := evidence
  rw [rows s y d] at canonical mirrors
  constructor
  · let pts := (s.bytecode y claims).base.points
    have addr : address.addressClaim =
        Protocol.EvalContext.mleAt (pointOf (Vector.ofFn address.aBc))
          (Protocol.Tables.bytecodeAddressClaim a.widths (fieldTable (s.trace d))
            (foldOf (s.nativeInput y claims address))
            (Protocol.Tables.bytecodeCycleWeight (pointOf (Vector.ofFn pts.r₃))
              (pointOf (Vector.ofFn pts.r₄)) (pointOf (Vector.ofFn pts.r₅)))) := canonical.1
    simp only [RecordValueChecked.unpack, folds s y claims address] at addr
    change address.addressClaim = Bytecode.configuredAddressClaimAt a s.native
      (bytecodeOccupancy f) address.points address.coefficients address.aBc (s.trace d)
    rw [Bytecode.configured_address_claim_eq_opening a s.native (bytecodeOccupancy f)
      address.points address.coefficients address.aBc (s.trace d)]
    rw [points] at addr ⊢
    exact addr
  · intro c covered
    have residual := mirrors c covered.2
    rw [Configured.digit_bc _ c covered.1] at residual
    simp only [CycleSource.nativeInput, RecordValueChecked.unpack] at residual
    unfold Bytecode.mirrorResidualAt
    rw [points]
    exact residual

/-- These claims are fixed before the bytecode draws. The existential witness
keeps the complete canonical input, including RAM products, the native r₅
increment and every sampled mirror. The added list keeps the optional r₃
increment before the shared address. -/
def Retained (d : f.Sheets) : Prop :=
  Added (Original.table f a) (s.addedColumns y (fun _ => none)) d (host.cyclePoint y.after.output) ∧
    ∃ out : s.BytecodeResult [],
      out.address.points = (s.bytecode y claims).base.points ∧
      Canonical (Original.table f a) (s.nativeInput y claims out.address) d ∧
      Delta (s.packet y claims out.ports.draws out.ports.point out.ports.fields)
        (placedRows f ((Original.placement f a ht hr hw).bit d))

/-- The native part of the witness on the very table used by the value check. -/
theorem retained_canonical (d : f.Sheets) (keep : Retained s y claims d) :
    ∃ address, CanonicalClaimsHold (s.nativeInput y claims address) (fieldTable (s.trace d)) := by
  obtain ⟨out, _, evidence, _⟩ := keep.2
  have native := evidence.1
  rw [rows s y d] at native
  exact ⟨out.address, native⟩

/-- The store equation is independent of the later points and fields. -/
theorem retained_delta (d : f.Sheets) (keep : Retained s y claims d)
    (ports : PortOutput (.ofPlaced f)) :
    Delta (s.packet y claims ports.draws ports.point ports.fields)
      (placedRows f ((Original.placement f a ht hr hw).bit d)) := by
  obtain ⟨_, _, _, delta⟩ := keep.2
  exact delta

/-- A store reservation supplies the registered fourth field even with zero
live records. Its opening ranges over all allocated ranks. -/
theorem retained_store (d : f.Sheets) (keep : Retained s y claims d)
    (occupied : (portGeometry f).occupied .store = true) :
    ∃ inc, increment (Crossings.fromRouter y.after) = some inc ∧
      (Crossings.fromRouter y.after).storeDelta = some inc.target ∧
      inc.target = ∑ rank ∈ Finset.range (f.ranks .store), ∑ bit ∈ Finset.range 128,
        inc.record rank * BinaryJoltQed.Records.PublicTiles.cubeWeight inc.theta bit *
          Reduce.Ports.bitValue (f.readRecord d (.crossing (.delta rank bit))) := by
  obtain ⟨out, _, _, delta⟩ := keep.2
  obtain ⟨inc, sent, target⟩ := y.increment_present occupied
  refine ⟨inc, sent, target, ?_⟩
  exact PacketClaims.delta_on_sheets (a := a) (time := ht) (ram := hr) (widths := hw)
    (s.packet y claims out.ports.draws out.ports.point out.ports.fields) d inc sent delta

variable (off : f.placement.integer.isSome = false)

/-- The original opening used by `withoutInteger`, on the returned packet. -/
def finishAt (out : s.BytecodeResult []) : Batches (Original.bundle f) :=
  s.finish y claims out.address
    (fun present => False.elim (Bool.false_ne_true (off.symm.trans present)))
    out.ports.draws out.ports.point out.ports.fields (.original (Original.access f a))

/-- The continuation of the memory value batch with its actual phase labels. -/
def batches : Batches (Original.bundle f) :=
  s.withBytecode y claims [] (finishAt s y claims off)

/-- The final window depends on the reservation sizes, even for idle families. -/
def lastWindow : Moves :=
  CrossingRegistration.finishMoves (oracles := Original.oracles f a ht) s.native
    (Original.placement f a ht hr hw)

/-- The last two windows of the memory schedule. -/
def schedule : Moves :=
  (CrossingRegistration.bytecodeMoves s.native f).followedBy (lastWindow s)

/-- The host prices cover the optional vector, the native and joint draws and
the scheduled rounds. The final reduction and opening each occur once. -/
def combinedErrors : Errors (schedule s).spec :=
  errors (CheckedPorts.bytecodeErrors s)
    (placedFinishErrors (o := Original.oracles f a ht) s.native (Original.placement f a ht hr hw))

private theorem finish_runs (out : s.BytecodeResult []) :
    (finishAt s y claims off out).Follows (lastWindow s).spec :=
  CrossingRegistration.finish_follows (source := s) (absent := off)
    (access := Original.access f a) (cycle := y) claims out
    (fun present => False.elim (Bool.false_ne_true (off.symm.trans present)))

/-- Every possible bytecode return fits the same continuation. -/
theorem follows : (batches s y claims off).Follows (schedule s).spec :=
  ⟨(lastWindow s).spec, rfl, finish_runs s y claims off⟩

include off in
private theorem added_none
    (bridge : f.placement.integer.isSome = true → Option (Reduce.Cycles.AddedColumnClaim 256)) :
    s.addedColumns y bridge = s.addedColumns y (fun _ => none) := by
  apply congrArg (s.addedColumns y)
  funext present
  exact (Bool.false_ne_true (off.symm.trans present)).elim

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
private theorem finish_checked (out : s.BytecodeResult []) (d : f.Sheets)
    (points : out.address.points = (s.bytecode y claims).base.points) :
    let last := lastWindow s
    let tail := finishAt s y claims off out
    @Checked (Original.bundle f) .empty Unit last.spec ⟨last.uniform⟩
      (tail.run last.spec (finish_runs s y claims off out)) d
      (CheckedPorts.Reports s y claims out d ∧ Retained s y claims d)
      (fun _ _ => True)
      (placedFinishErrors (o := Original.oracles f a ht) s.native
        (Original.placement f a ht hr hw)) := by
  intro last tail
  let _ : Choreo.HasUniformChallenges last.spec := ⟨last.uniform⟩
  refine Router.Slots.Checked.weaken
    (checked_finish_original s off y claims out d) ?_ (fun _ _ ok => ok)
  intro holds
  obtain ⟨canonical, columns, blocks, delta⟩ :=
    PacketClaims.finish_input_projects s y claims out off d holds
  erw [added_none s y off] at columns
  exact ⟨⟨canonical_address s y claims out.address d points canonical, blocks⟩,
    columns, out, points, canonical, delta⟩

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
/-- Check the last part of the no-integer memory script on the original
commitment. Only a passing prefix needs a continuation. Its own address
supplies the canonical witness, and its own fields are opened on the same
sheets. The root retains all late equations at the fixed earlier points.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify`,
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream` -/
theorem checked_bytecode_finish (d : f.Sheets) :
    @Checked (Original.bundle f) .empty Unit (schedule s).spec ⟨(schedule s).uniform⟩
      ((batches s y claims off).run (schedule s).spec (follows s y claims off)) d
      (CheckedPorts.BeforeCoefficients s y claims d ∧ Retained s y claims d)
      (fun _ _ => True) (combinedErrors s) := by
  let occupied := !(occupiedFamilies (portGeometry f)).isEmpty
  let later := placedFinishErrors (o := Original.oracles f a ht) s.native
    (Original.placement f a ht hr hw)
  have first := CheckedPorts.checked_bytecode_with s y claims d (Retained s y claims)
  refine CrossingRegistration.checked_step
    (q := (lastWindow s).spec) (uq := ⟨(lastWindow s).uniform⟩)
    (schedule := (schedule s).spec) (uniform := ⟨(schedule s).uniform⟩)
    (s.bytecodeProtocol y claims [] ()) (PhaseMap.hosted .memoryBytecode (2 + occupied.toNat))
    (finishAt s y claims off) (finish_runs s y claims off) (follows s y claims off) d
    (mid := fun out e => CheckedPorts.Reports s y claims out e ∧ Retained s y claims e)
    (err := CheckedPorts.bytecodeErrors s) later (combinedErrors s) (fun _ => rfl) first ?_
  intro tr result _passed
  have facts := CheckedPorts.bytecode_facts s y claims d tr
  have same : result.2.2 = d := facts.1
  have points : result.2.1.address.points = (s.bytecode y claims).base.points :=
    congrArg (fun out : s.BytecodeResult [] => out.address.points) facts.2.1
  rw [same]
  exact finish_checked s y claims off result.2.1 d points

end BinaryJoltQed.Piop.Composition.Epoch1.BytecodeFinish
