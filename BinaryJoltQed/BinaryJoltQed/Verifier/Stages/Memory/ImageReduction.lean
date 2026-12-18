import BinaryJoltQed.Verifier.Stages.Configured

/-!
# The image reduction of a committed program

For a committed program the verifier cannot evaluate the initial memory image itself. The prover
instead supplies the image's contribution to the RAM claim at the point of the memory read
check, and a Sum-check reduces that supplied claim to evaluations of the committed program's
image columns, which the final opening checks. The prover sends these messages right after the
memory read check, in a proof that starts the execution (one without an incoming snapshot).

## Main definitions

* `ImageReduction.Message`: the supplied claim, the Sum-check rounds and the column evaluations.

## Main results

This module states no theorems.
-/

namespace BinaryJoltQed.Verifier.Stages.Memory.ImageReduction

open Transcript

/-- The messages of the image reduction: the supplied claim about the initial memory image, then
the Sum-check that reduces it, ending in the evaluations of the 256 image columns of the
committed program. `crates/binary-jolt-verifier/src/proof/values.rs::ImageBatchProof` -/
structure Message where
  /-- The supplied claim: the initial image's contribution at the RAM address point and bit
  point of the memory read check. It is the input claim of the reduction. Rust field
  `ram_initial_image`. -/
  suppliedImageClaim : F128
  /-- The Sum-check rounds; Lean does not fix their number and degree yet. Rust field
  `batch`, its rounds. -/
  rounds : UnshapedRounds
  /-- The evaluations of the 256 image columns at the final point, in column order. Rust field
  `batch`, its values (`crates/binary-jolt-verifier/src/proof/values.rs::StaticColumns`). -/
  imageColumns : Vector F128 256

end BinaryJoltQed.Verifier.Stages.Memory.ImageReduction
