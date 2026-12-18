import BinaryJoltQed.Piop.Composition.Proofs.LiveSchedule

/-!
# The schedule determined by the header

The public dimensions determine the moves for every possible sequence of claims.

## Main definitions

`headerMoves` gives the schedule and its uniform samplers.

## Main results

* `afterCommit_follows` checks that schedule against the batches of every instance.
* `schedule_exists` gives the common tail of the first oracle message.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction

-- CHECK: crates/binary-jolt-verifier/src/hosting.rs::Hosting::before_bigint_records
-- CHECK: crates/binary-jolt-verifier/src/hosting.rs::Hosting::with_port_schedule
/-- The batches of any admitted mask-3 instance follow the header schedule for every
sequence of output claims. The final PC and the program rows do not enter the windows.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
theorem afterCommit_follows {shape : Spec.Shape} (inst : Spec.Instance shape)
    (mask : shape.configuration.mask = 3) :
    (afterCommit inst mask).Follows (headerMoves shape mask).spec := by
  unfold headerMoves afterCommit
  rw [dite_eq_left (show Nonempty (Spec.Instance shape) from ⟨inst⟩)]
  split
  · rename_i absent
    split
    · exact empty_follows inst mask
    · rename_i _ present
      cases absent.symm.trans present
  · rename_i plan selected
    let recovered := plan_recovered inst plan selected
    let integer := shape.placement.integer.get (Option.isSome_iff_exists.mpr recovered.1)
    let sparse := (Integer.Records.arithmeticPlan inst.header.integerCapacity inst.header.integerCount plan).get
      (Option.isSome_iff_exists.mpr recovered.2)
    let live : LivePlan inst :=
      ⟨mask, plan, integer, sparse, selected, (Option.some_get _).symm, (Option.some_get _).symm⟩
    split
    · rename_i absent
      cases absent.symm.trans selected
    · rename_i other present
      obtain rfl := Option.some.inj (selected.symm.trans present)
      exact live.batches_follows

-- CHECK: crates/binary-jolt-verifier/src/hosting.rs::Hosting::before_bigint_records
-- fixes the windows before any of the batches runs.
/-- A mask-3 header fixes the types and order of every message and uniform draw.
Neither the public program nor the claims returned by earlier batches change the
schedule. A shape with no instance needs no moves after the first commitment. -/
theorem schedule_exists (shape : Spec.Shape) (mask : shape.configuration.mask = 3) :
    ∃ spec : OracleProtocolSpec, Nonempty (Choreo.HasUniformChallenges spec) ∧
      (IsEmpty (Spec.Instance shape) → spec = OracleProtocolSpec.done) ∧
      ∀ inst : Spec.Instance shape, (afterCommit inst mask).Follows spec := by
  refine ⟨(headerMoves shape mask).spec, ⟨⟨(headerMoves shape mask).uniform⟩⟩, ?_,
    fun inst => afterCommit_follows inst mask⟩
  intro empty
  have impossible : ¬ Nonempty (Spec.Instance shape) := fun ⟨inst⟩ => empty.false inst
  unfold headerMoves
  rw [dite_eq_right impossible]
  rfl

end BinaryJoltQed.Piop.Composition
