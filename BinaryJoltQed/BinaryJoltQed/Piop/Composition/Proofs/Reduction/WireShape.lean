import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Exchange
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.TailShape
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ResumeCycles
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.BindOuter

/-!
# A common wire from the public outer batch through the original opening

With no M reservation, cycles follow slots inside each successful registration branch.
A rejected crossing reply still ends at that reply. The choice in `spec` fixes
dimensions only. `remaining` transports a supplied family of scripts, always
using the script of the actual instance.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.WireShape

open Interactive Interaction
open Spec.Epoch1 (Shape Instance)
open Commitment (Bundle)
open CrossingRegistration

variable {s : Shape}

/-- The callback and the dimension proof use the same reader and original sheets. -/
theorem localTail_eq (i : Instance s) :
    ResumeCycles.localTail i = TailShape.localTail i := rfl

/-- The equality includes the samplers of the cycle and memory batches. -/
theorem sameTail (i j : Instance s) :
    ResumeCycles.localTail i = ResumeCycles.localTail j :=
  (localTail_eq i).trans ((TailShape.sameTail i j).trans (localTail_eq j).symm)

/-- The outer batch precedes a single exchange. Only successful registrations
reach slots and the subsequent pending split.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def localWire (i : Instance s) : OracleProtocolSpec :=
  OuterBind.spec s (GroupedSlots.wire i.frame (ResumeCycles.localTail i).spec)

@[reducible] instance localWireUniform (i : Instance s) :
    Choreo.HasUniformChallenges (localWire i) :=
  @Choreo.HasUniformChallenges.append (IndexedOuter.spec s)
    (fun _ => GroupedSlots.wire i.frame (ResumeCycles.localTail i).spec)
    (IndexedOuter.specUniform s)
    (fun _ => @GroupedSlots.wireUniform i.frame (ResumeCycles.localTail i).spec
      ⟨(ResumeCycles.localTail i).uniform⟩)

/-- The ranks, value-point types, pointer presence and slot exit all reduce
to fields of the shape. This covers all four masks, including idle and
single-rank reservations, for every continuation and every reply.
`crates/binary-jolt-verifier/src/statement/straddle.rs::FamilyDescriptor::straddle_records` -/
theorem sameExchange (i j : Instance s) (q : OracleProtocolSpec) :
    GroupedSlots.wire i.frame q = GroupedSlots.wire j.frame q := rfl

/-- Programs and final PCs may differ. Only the complete wire is identified. -/
theorem sameWire (i j : Instance s) : localWire i = localWire j :=
  congrArg (OuterBind.spec s)
    ((congrArg (fun tail : Moves => GroupedSlots.wire i.frame tail.spec) (sameTail i j)).trans
      (sameExchange i j (ResumeCycles.localTail j).spec))

open Classical in
/-- An uninhabited shape has no reader and requires no draws after the sheets. -/
def spec (s : Shape) : OracleProtocolSpec :=
  if h : Nonempty (Instance s) then localWire (Classical.choice h)
  else OracleProtocolSpec.done

theorem spec_eq (i : Instance s) : spec s = localWire i := by
  rewrite [spec, dite_eq_left (show Nonempty (Instance s) from ⟨i⟩)]
  exact sameWire _ i

theorem spec_empty (h : ¬ Nonempty (Instance s)) : spec s = OracleProtocolSpec.done := by
  rw [spec, dite_eq_right h]

@[reducible] instance specUniform (s : Shape) : Choreo.HasUniformChallenges (spec s) := by
  unfold spec
  split
  · rename_i h
    exact localWireUniform (Classical.choice h)
  · exact Choreo.HasUniformChallenges.done

/-- Read a public transcript at the actual instance's dimensions. -/
def pull (i : Instance s) : OracleTranscript (spec s) → OracleTranscript (localWire i) :=
  GroupedSlots.pull (spec_eq i)

/-- Every local transcript, including a stopped one, also has a public index. -/
def push (i : Instance s) : OracleTranscript (localWire i) → OracleTranscript (spec s) :=
  GroupedSlots.pull (spec_eq i).symm

private theorem pull_cancel {p q : OracleProtocolSpec} (h : p = q) (tr : OracleTranscript p) :
    GroupedSlots.pull h.symm (GroupedSlots.pull h tr) = tr := by
  cases h
  rfl

theorem push_pull (i : Instance s) (tr : OracleTranscript (spec s)) :
    push i (pull i tr) = tr :=
  pull_cancel (spec_eq i) tr

theorem pull_push (i : Instance s) (tr : OracleTranscript (localWire i)) :
    pull i (push i tr) = tr :=
  pull_cancel (spec_eq i).symm tr

variable {B D : OracleBundle} {Y : Type}

/-- Change only the wire of a finished script, retaining its input and output bundles. -/
def align (i : Instance s) (script : Script B D Y (localWire i)) : Script B D Y (spec s) :=
  GroupedSlots.align (spec_eq i) script

/-- The complete ordered checks, return and output datum agree on every play. -/
theorem align_eval (i : Instance s) (script : Script B D Y (localWire i))
    (d : B.Data) (tr : OracleTranscript (spec s)) :
    (align i script).eval d tr = script.eval d (pull i tr) :=
  GroupedSlots.align_eval (spec_eq i) script d tr

/-- Adapt a family of instance scripts to the interface after the sheet message.
The caller supplies the entire script for each instance, including its continuation. -/
def remaining (scripts : ∀ i : Instance s, Script (Bundle s) .empty Unit (localWire i)) :
    SheetExtraction.Remaining s (spec s) :=
  fun i => align i (scripts i)

theorem remaining_eval (scripts : ∀ i : Instance s, Script (Bundle s) .empty Unit (localWire i))
    (i : Instance s) (d : (Bundle s).Data) (tr : OracleTranscript (spec s)) :
    (remaining scripts i).eval d tr = (scripts i).eval d (pull i tr) :=
  align_eval i (scripts i) d tr

end BinaryJoltQed.Piop.Composition.Epoch1.WireShape
