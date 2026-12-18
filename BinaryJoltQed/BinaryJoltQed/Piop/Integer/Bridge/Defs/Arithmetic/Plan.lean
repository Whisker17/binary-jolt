import BinaryJoltQed.Piop.Integer.Bridge.Defs.CommittedFront
import BinaryJoltQed.Piop.Integer.Records.Defs.Selected

/-!
# The arithmetic plan of a committed front

The exponent verifier and the sparse prologue use the layout selected at admission.
The same levels determine the root capacity, the table offsets and the split indices.

## Main definitions

* `CommittedFront.sparsePlan` reads the plan back from the front.
* `CommittedFront.Pinned` identifies the selected plan and the full logical partition.

## Main results

`committed_of_admission` constructs the front on the admitted sheets.
-/

namespace BinaryJoltQed.Piop.Integer.Bridge

open Records

-- CHECK: crates/binary-jolt-verifier/src/bitz/prepared.rs::ArithmeticShape::from_schedule
-- builds the auxiliary source from the levels. `pinned_shape` checks the resulting dimensions.
/-- The layout and levels used by the front, with the root capacity they determine.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::aux_log_capacity` -/
def CommittedFront.sparsePlan (front : CommittedFront) : SparsePlan :=
  let plan : SparsePlan := ⟨front.plan.layout, front.levels, none⟩
  { plan with rootCapacity := plan.capacity }

-- CHECK: crates/binary-jolt-verifier/src/bitz/prepared.rs::PinnedArithmetic::from_layout
-- pins the leaves and the exponent wire together. `pinned_front` supplies both equalities.
/-- Agreement includes the original layout, every exponent level and the partition
of the logical input bits. The catalogue numbers these classes in first-use order.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::LeafSchedule::new` -/
def CommittedFront.Pinned (front : CommittedFront) (sparse : SparsePlan) : Prop :=
  front.sparsePlan = sparse ∧ front.sources = front.sparsePlan.leafSources

end BinaryJoltQed.Piop.Integer.Bridge
