import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.Commitment
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.AdmittedShape
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Original
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

/-!
# The schedule after slots without an integer reservation

`localTail` starts at cycles and ends at the original opening. `sameTail` identifies
the moves and their uniform samplers across public instances of one shape. The
readers can have different programs and final PCs. Only their dimensions enter
the comparison.

`crossingDimensions` and `sameCrossing` give the indices for the preceding value
messages, including the distinction between absent and zero-bit reservations.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.TailShape

open Interactive Interaction PFunctor Verifier.Transcript
open Spec.Epoch1 (Shape Instance)
open Commitment (reader)
open CrossingRegistration (families oneSpec Point)
open Reduce.Ports.Epoch1 (Geometry crossingClaimCount portProtocolSpec)
open CrossingRegistration.AdmittedShape (dimension crossing_capacity)
open private CrossingRegistration.cycleMoves CrossingRegistration.memoryMoves
  CrossingRegistration.bytecodeMoves CrossingRegistration.finishMoves
  CrossingRegistration.lastMoves CrossingRegistration.columnCount from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

variable {s : Shape}

/-- The schedule used by the no-reservation continuation on the original sheets.
The grouped slot exchange has already consumed the slot rounds.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`,
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
def localTail (i : Instance s) : Moves :=
  let r := reader i
  let p := Original.placement i.frame r.admitted r.time r.ram r.widths
  (CrossingRegistration.cycleMoves r.admitted.logT (families i.frame)).followedBy
    (CrossingRegistration.memoryMoves (oracles := Original.oracles i.frame r.admitted r.time)
      r.program p)

@[reducible] instance localTailUniform (i : Instance s) :
    Choreo.HasUniformChallenges (localTail i).spec :=
  ⟨(localTail i).uniform⟩

/-- The capacity test chooses the mask independently of live counts. A reservation
of one rank has dimension `some 0` and still contributes a value point.
`crates/binary-jolt-verifier/src/statement/straddle.rs::FamilyDescriptor::straddle_records`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::draw` -/
theorem crossingDimensions (i : Instance s) (f : Straddle.Family) :
    let n := Full.Epoch1.familyCapacity s.records (Spec.Epoch1.familyKind f)
    i.frame.ranks f = n ∧ i.frame.logRecords f = Nat.clog 2 n ∧
    (portGeometry i.frame).occupied f = (n != 0) ∧
    dimension i.frame f =
      (if n = 0 then none else some (Nat.clog 2 n)) ∧
    Point i.frame f = (Fin (Nat.clog 2 n + f.valueBits) → F128) := by
  obtain ⟨ranks, bits, _, _, _, dim⟩ := crossing_capacity i f
  exact ⟨ranks, bits, rfl, dim, rfl⟩

/-- The optional load and store exponents select all four masks, in key order.
The same mask gives the number of coordinates in the post-cycle draw. -/
theorem maskDimensions (i : Instance s) :
    (families i.frame).load = dimension i.frame .load ∧
    (families i.frame).store = dimension i.frame .store ∧
    (families i.frame).crossingCount =
      (dimension i.frame .load).isSome.toNat + (dimension i.frame .store).isSome.toNat :=
  ⟨rfl, rfl, rfl⟩

/-- Both families retain the same class census, message types and success and
failure branches for any common continuation. -/
theorem sameCrossing (i j : Instance s) (f : Straddle.Family) :
    i.frame.ranks f = j.frame.ranks f ∧
    i.frame.logRecords f = j.frame.logRecords f ∧
    i.frame.census f = j.frame.census f ∧
    Point i.frame f = Point j.frame f ∧
    ∀ q, oneSpec i.frame f q = oneSpec j.frame f q :=
  ⟨rfl, rfl, rfl, rfl, fun _ => rfl⟩

/-- The port host, cycle family list and slot exit use the same two reservations. -/
theorem sameGeometry (i j : Instance s) :
    portGeometry i.frame = portGeometry j.frame ∧
    Geometry.ofPlaced i.frame = Geometry.ofPlaced j.frame ∧
    families i.frame = families j.frame ∧
    (families i.frame).exitShape = (families j.frame).exitShape ∧
    i.frame.placement.integer = j.frame.placement.integer :=
  ⟨rfl, rfl, rfl, rfl, rfl⟩

/-- The native path has no integer provider in either M configuration. The
configuration still controls the advice coefficient in the bytecode draw. -/
theorem unreserved (off : s.placement.integer = none) (i : Instance s) :
    families i.frame = cycleFamilies (portGeometry i.frame) false ∧
    (bytecodeOccupancy i.frame).advice = false ∧ s.bitzPlan = none := by
  have absent : i.frame.placement.integer.isSome = false := congrArg Option.isSome off
  exact ⟨congrArg (cycleFamilies (portGeometry i.frame)) absent, absent,
    i.placed.plan_none_iff.mpr (i.placed.integer_none_iff.mp off)⟩

/-- The address exponent is computed from the selected widths. Admission
identifies their sum with the public program-table exponent. -/
theorem readerDimensions (i : Instance s) :
    let r := reader i
    r.admitted.logT = s.logT ∧ r.admitted.logKRam = s.logKRam.toNat ∧
    r.admitted.widths = s.widths ∧ r.admitted.logKBytecode = s.logKBytecode ∧
    r.program.configuration = s.configuration := by
  intro r
  have layout : Verifier.LayoutFacts s.logKBytecode s.logKRam.toNat s.widths := i.placement.2.1
  exact ⟨r.time.symm, r.ram.symm, r.widths.symm,
    (congrArg Protocol.Tables.logKBytecode r.widths.symm).trans layout.2.2.2,
    r.config⟩

/-- The native table reads sheet zero. The final reduction and opening retain
every sheet bit, including any growth due to the crossing reservations. -/
abbrev windows (i : Instance s) : NativeWindows :=
  tableWindows (reader i).program (Original.table i.frame (reader i).admitted)
    (portGeometry i.frame)

/-- The two sheet exponents have different roles even when both are zero.
`crates/binary-jolt-verifier/src/verifier/commitments.rs::commitment_geometry`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream` -/
theorem windowDimensions (i : Instance s) :
    (windows i).cycles = s.logT ∧ (windows i).widths = s.widths ∧
    (windows i).advice = s.configuration.adv ∧
    (windows i).ports = portGeometry i.frame ∧
    (windows i).traceSheets = 0 ∧ (windows i).sheets = s.placement.logSheets ∧
    (windows i).sheets = i.dimensions.logCommittedSheets ∧
    (windows i).cycles + (windows i).sheets = i.dimensions.logCommittedRows := by
  refine ⟨(reader i).time.symm, (reader i).widths.symm, ?_, rfl, rfl, rfl, rfl, (reader i).height⟩
  change (reader i).program.configuration.adv = _
  rw [(reader i).config]

theorem sameWindows (i j : Instance s) : windows i = windows j := by
  unfold windows tableWindows
  congr 1
  · exact (reader i).time.symm.trans (reader j).time
  · exact (reader i).widths.symm.trans (reader j).widths
  · rw [(reader i).config, (reader j).config]

/-- The coefficient count uses the configured consumer even on the enabled
empty branch. Both crossings together add only one further coefficient.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadAddressChallenges` -/
theorem bytecodeDraws (i : Instance s) :
    17 + Memory.Bytecode.addedDraws (reader i).program (bytecodeOccupancy i.frame) =
      17 + s.configuration.adv.toNat +
        ((portGeometry i.frame).occupied .load || (portGeometry i.frame).occupied .store).toNat := by
  unfold Memory.Bytecode.addedDraws
  rewrite [(reader i).config, Nat.add_assoc]
  rfl

private theorem sameAddress (i j : Instance s) :
    addressShape (reader i).admitted = addressShape (reader j).admitted :=
  congrArg (fun w : NativeWindows =>
    (⟨1, Protocol.Tables.logKBytecode w.widths, w.bytecode_pos, fun _ => 2,
      fun _ => Nat.zero_lt_succ 1, 1⟩ : Hosted.NativeShape)) (sameWindows i j)

private theorem sameBytecode (i j : Instance s) :
    CrossingRegistration.bytecodeMoves (reader i).program i.frame =
      CrossingRegistration.bytecodeMoves (reader j).program j.frame := by
  have draws := (bytecodeDraws i).trans (bytecodeDraws j).symm
  exact congrArg₂ (fun (n : ℕ) (a : Hosted.NativeShape) =>
    Moves.batch (OracleProtocolSpec.challenge (Fin n → F128)
      (FreeM.append (portProtocolSpec (.ofPlaced i.frame) a []) fun _ => OracleProtocolSpec.done)))
    draws (sameAddress i j)

private abbrev placed (i : Instance s) :=
  let r := reader i
  Original.placement i.frame r.admitted r.time r.ram r.widths

private theorem sameFinish (i j : Instance s) :
    CrossingRegistration.finishMoves
      (oracles := Original.oracles i.frame (reader i).admitted (reader i).time)
      (reader i).program (placed i) =
      CrossingRegistration.finishMoves
        (oracles := Original.oracles j.frame (reader j).admitted (reader j).time)
        (reader j).program (placed j) :=
  congrArg (fun w => CrossingRegistration.lastMoves w (CrossingRegistration.columnCount i.frame)
    (crossingClaimCount (.ofPlaced i.frame))) (sameWindows i j)

private theorem sameMemory (i j : Instance s) :
    CrossingRegistration.memoryMoves
      (oracles := Original.oracles i.frame (reader i).admitted (reader i).time)
      (reader i).program (placed i) =
      CrossingRegistration.memoryMoves
        (oracles := Original.oracles j.frame (reader j).admitted (reader j).time)
        (reader j).program (placed j) := by
  let plan := (Epoch1.readPlan (portGeometry i.frame)).toPortPlan
  have time := (reader i).time.symm.trans (reader j).time
  have ram := (reader i).ram.symm.trans (reader j).ram
  exact congrArg₂ Moves.followedBy
    (congrArg₂ (fun k t => Moves.batch (Memory.Read.configuredProtocolSpec plan k t)) ram time)
    (congrArg₂ Moves.followedBy
      (congrArg (fun t => Moves.batch (Memory.Value.valueEvaluationProtocolSpec t
        (Memory.Read.writerCount plan))) time)
      (congrArg₂ Moves.followedBy (sameBytecode i j) (sameFinish i j)))

/-- Equality of the complete post-slot schedules, including the sampling data.
This compares dimensions alone. Its use for a no-integer script requires the
absent placement, independently of whether M is enabled. -/
theorem sameTail (i j : Instance s) : localTail i = localTail j :=
  congrArg₂ Moves.followedBy
    (congrArg (fun t => CrossingRegistration.cycleMoves t (families i.frame))
      ((reader i).time.symm.trans (reader j).time))
    (sameMemory i j)

/-- Rewrite the common continuation inside the successful registration branches. -/
theorem sameSpec (i j : Instance s) : (localTail i).spec = (localTail j).spec :=
  congrArg Moves.spec (sameTail i j)

end BinaryJoltQed.Piop.Composition.Epoch1.TailShape
