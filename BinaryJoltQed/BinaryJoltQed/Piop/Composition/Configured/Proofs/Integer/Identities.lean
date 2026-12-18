import BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer.Placement
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer.RecordChecks
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer.SparseSound

/-!
# Integer identities on the decoded list

Each list position contributes separately to advice parity, even when records repeat.
The verifier checks coverage even when the reservation has no live records.
-/

namespace BinaryJoltQed.Piop.Composition.Configured.LivePlan

open Integer Integer.Records

variable {s : Spec.Shape} {inst : Spec.Instance s} (live : LivePlan inst)

/-- At each decoded rank, the pointer identifies the cycle and the tile determines the opcode.
The front checks the virtual record at that rank using the same advice bits as the decoder.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_live_counts`,
`crates/binary-jolt-verifier/src/bitz/bridge/classes.rs::membership_at`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` -/
theorem integerIdentities_of_covered (sheets : Witness s)
    (dense : IntegerEquationsHold live.front.stage.plan.system (live.front.stage.bits sheets))
    (sparse : ∀ op i, i < live.front.stage.plan.layout.counts op →
      SparseChecksHold op (live.front.stage.plan.recordsOf sheets op i))
    (covered : live.Covered sheets) : IntegerIdentities inst sheets := by
  obtain ⟨_, read, view, _, _, _, d, matched, rfl, facts⟩ := covered
  have digits := live.decoded_digits matched d facts.hot facts.pointers
  exact integerIdentities_of_bridge inst (read d) view d matched.native
    (matched.commitment.trace d) facts.selected facts.pointers facts.parity facts.membership
    (live.decoded_view_length (read d) matched)
    (live.decoded_placement matched d facts.hot facts.pointers)
    (live.decoded_recordChecks (read d) dense sparse digits (live.decoded_advice_bit (read d)))

/-- For a reserved M table, the arithmetic and coverage batches prove the integer
identities on the original sheets.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` -/
theorem integerIdentities (count : PublishedPrimeCountBound) (sheets : Witness s) :
    live.batches.Proves s sheets (IntegerIdentities inst sheets) :=
  (live.sparse_checks count sheets).mono fun ⟨dense, sparse, covered⟩ =>
    live.integerIdentities_of_covered sheets dense sparse covered

end BinaryJoltQed.Piop.Composition.Configured.LivePlan
