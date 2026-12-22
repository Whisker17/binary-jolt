import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.MachineTail
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.ReadSupport
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.ValueSupport

/-!
# Honest memory support for the selected cycle result

The read and value batches use the same records and original sheets. The
remaining joint host receives the entire memory report, including the slot
target and any protected and written store endpoints.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.MemorySupport

open Spec.Epoch1 (Shape Instance)
open Commitment (Bundle Committed reader)
open CrossingRegistration

variable {s : Shape} (off : s.placement.integer = none) (i : Instance s)
    (route : Straddle.Family → ℕ → ℕ) (xs : Selections i.frame)
    (cycle : CycleResult (ResumeCycles.plan off i route xs).host
      (ResumeCycles.plan off i route xs).source.links (ResumeCycles.placement i))

/-- The remaining obligation on every qualifying report. The empty list
excludes preceding integer claims. Occupied crossings still join bytecode.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
def Continuation (data : i.frame.Sheets) : Prop :=
  let plan := ResumeCycles.plan off i route xs
  let source := plan.source
  ∀ claims, ValueSupport.Reports source cycle data claims →
    (source.withBytecode cycle claims [] fun output =>
      source.finish cycle claims output.address
        (fun present => False.elim (Bool.false_ne_true (plan.absent.symm.trans present)))
        output.ports.draws output.ports.point output.ports.fields
        (.original (Original.access i.frame (reader i).admitted))).CompleteAt data

/-- For any reservation mask, the configured input gives honest read support
at the cycle's own point. The value step retains the full configured read,
including the writer even when the store reservation has no live rows.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::PortBatchInputs::new` -/
theorem complete_withoutInteger (data : i.frame.Sheets)
    (input : MachineTail.InputAt (ResumeCycles.plan off i route xs) cycle data)
    (rest : Continuation off i route xs cycle data) :
    let plan := ResumeCycles.plan off i route xs
    (withoutInteger plan.source plan.absent (Original.access i.frame (reader i).admitted)
      cycle).CompleteAt data := by
  intro plan
  let g := portGeometry i.frame
  have valid := (ReadSupport.configured_iff (readConfig plan.program) (Original.bundle i.frame)
    plan.source.trace (cycle.reads plan.program).toInput (slotTarget g cycle.fields)
    (readPlan g).toPortPlan (MachineTail.hooksAt plan cycle) data).mp input
  exact ValueSupport.complete_withoutInteger (frame := i.frame) (a := (reader i).admitted)
    (time := (reader i).time) (ram := (reader i).ram) (widths := (reader i).widths)
    (host := plan.host) plan.source cycle data plan.absent
    (ReadSupport.cycle_read_honest plan.source cycle data valid) rest

/-- With both crossing capacities zero, the commitment supplies the machine
facts. The native opening at this return supplies the four read claims.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::from_upstream` -/
theorem of_committed (d : (Bundle s).Data) (absent : ∀ f, i.frame.ranks f = 0)
    (committed : Committed i d)
    (native : cycle.after.output.nativeOpening =
      (ResumeCycles.plan off i route xs).host.native.batch.openingAt
        cycle.after.output.linked cycle.after.output.point d.2)
    (rest : Continuation off i route xs cycle d.2) :
    let plan := ResumeCycles.plan off i route xs
    (withoutInteger plan.source plan.absent (Original.access i.frame (reader i).admitted)
      cycle).CompleteAt d.2 := by
  have machine := MachineTail.of_committed i d off absent committed route xs cycle
  have four := MachineTail.four_of_native (ResumeCycles.plan off i route xs) cycle d.2 native
  exact complete_withoutInteger off i route xs cycle d.2 (machine.2.mpr four) rest

end BinaryJoltQed.Piop.Composition.Epoch1.MemorySupport
