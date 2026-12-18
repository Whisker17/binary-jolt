import BinaryJoltQed.Piop.Integer.Bridge.Defs.Hosted.Openings
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Arithmetic.Geometry
import BinaryJoltQed.Piop.Integer.Proofs.Phases
import BinaryJoltQed.Piop.Integer.Records.Proofs.Security

/-!
# Hosting the members of the selected arithmetic plan

The verifier constructs the member list before reading the outer proof. Its shape
fixes the types of the reports that registration will consume.

## Main definitions

* `HostedSparse` keeps the prologue output together with these typed reports.

## Main results

* `hosted_batch` constructs the batch for every output of the configured prologue.
-/

namespace BinaryJoltQed.Piop.Integer.Bridge

open Interactive Hosted Records
open private shape_wf from BinaryJoltQed.Piop.Integer.Records.Proofs.Security

-- CHECK: crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream
-- builds the members from the same sparse prologue. `pinned_shape` identifies the selected
-- geometry and `sparseBatch_exists` constructs the members at the original draws.
/-- The selected plan supplies the represented batch used by `HostedSparse`. Its member
windows, degrees and numbers of outputs are independent of the committed data. -/
theorem hosted_batch {front : CommittedFront} {sparse : SparsePlan}
    (pinned : front.Pinned sparse) (valid : sparse.Admitted) (split : front.stage.Split)
    (prologue : SparseOutput front.stage.Stage (front.stage.sparseShape split).drawCount) :
    ∃ batch : SparseBatch front.stage.extended, batch.Represents (front.stage.sparseShape split)
      (front.stage.sparseInput split) (front.stage.sourcesForSparse (front.stage.sparseShape split))
      (front.stage.prologueOutput split prologue).2 := by
  apply sparseBatch_exists
  rw [pinned_shape pinned split]
  apply shape_wf (some sparse)
  intro other present
  obtain rfl := Option.some.inj present
  exact valid

end BinaryJoltQed.Piop.Integer.Bridge
