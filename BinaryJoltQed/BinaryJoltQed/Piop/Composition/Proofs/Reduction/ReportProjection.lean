import BinaryJoltQed.Piop.Composition.Proofs.Reduction.AddressReports
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.BasePoint
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CheckedPorts
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PacketClaims

/-!
# Native reports and base checks at the returned read address

The retained packet supplies one canonical reduction on the original sheets.
Only the late parameters vary in the base tests. The read address stays fixed.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.BytecodeFinish

open Verifier (Admitted)
open Integer.Bridge (JoinHost)
open Reduce.Cycles (pointOf)
open Reduce.Ports.Epoch1 (placedRows)
open PacketClaims (Added Canonical Delta)
open CrossingRegistration (AddressReduction AddressReports original_address_rows reports_of_address)

variable {a : Admitted} {f : Spec.Epoch1.PlacedHeader}
    {ht : f.logT = a.logT} {hr : f.logKRam = a.logKRam} {hw : f.widths = a.widths}
    {host : JoinHost a (Original.oracles f a ht)}
    (s : CycleSource host (Original.placement f a ht hr hw))
    (y : CycleResult host s.links (Original.placement f a ht hr hw))
    (c : MemoryClaims (geometry := portGeometry f) s.native (Original.table f a)
      ((Crossings.fromRouter y.after).sources s.records))

/-- Project the native part of the finish state before the coefficient draw.
The packet witness stays local. The caller can retain it for the store projection.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::from_upstream`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::PortBatchInputs::new` -/
theorem reports_of_retained (off : f.placement.integer.isSome = false) (d : f.Sheets)
    (before : CheckedPorts.BeforeCoefficients s y c d)
    (added : Added (Original.table f a) (s.addedColumns y (fun _ => none)) d
      (host.cyclePoint y.after.output))
    (packet : ∃ out : s.BytecodeResult [],
      out.address.points = (s.bytecode y c).base.points ∧
      Canonical (Original.table f a) (s.nativeInput y c out.address) d ∧
      Delta (s.packet y c out.ports.draws out.ports.point out.ports.fields)
        (placedRows f ((Original.placement f a ht hr hw).bit d))) :
    AddressReports s y c d ∧
      BasePoint f ((Original.placement f a ht hr hw).bit d) (y.ports s.records c).shared.address := by
  obtain ⟨⟨halt, identity, _⟩, late⟩ := before
  obtain ⟨out, _, evidence, _⟩ := packet
  obtain ⟨canonical, mirrors⟩ := evidence
  have rows := original_address_rows s d
  rw [rows] at canonical mirrors
  have cycle : pointOf (s.nativeInput y c out.address).r₃ = host.cyclePoint y.after.output := by
    funext j
    change (Vector.ofFn (host.cyclePoint y.after.output))[j] = _
    simp
  have red : AddressReduction (s.nativeInput y c out.address)
      (s.addedColumns y (fun _ => none)) (s.trace d) := by
    refine ⟨canonical, mirrors, ?_⟩
    intro col mem
    rw [cycle, ← rows]
    exact added col mem
  exact ⟨reports_of_address s y c d out (fun _ => none) off rows red halt identity,
    late_base_point (frame := f) (bits := (Original.placement f a ht hr hw).bit d)
      (I := y.ports s.records c) late⟩

end BinaryJoltQed.Piop.Composition.Epoch1.BytecodeFinish
