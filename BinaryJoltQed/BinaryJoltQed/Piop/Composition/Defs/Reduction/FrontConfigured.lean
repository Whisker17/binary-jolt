import BinaryJoltQed.Piop.Composition.Configured.Defs.Arithmetic
import BinaryJoltQed.Piop.Composition.Defs.Reduction.Front

/-!
# The configured arithmetic branch

RV64IM and RV64IM_Zicclsm use the same sparse checks and the same registration
procedure. The placement determines whether the cycle host also has crossing gathers.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

/-- Use the configured plan's own prime choice, exponent schedule and sparse draw.
The branch without a reservation enters the native outer batch separately.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_prepared_stream`,
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_batch` -/
def fromConfiguredArithmetic {shape : Spec.Shape} {inst : Spec.Instance shape}
    (live : Configured.LivePlan inst) (branches : FrontBranches live.front) :
    Batches (original shape) :=
  live.arithmetic (fun one => (branches.single one).afterDraw)
    (fun many => (branches.multiple many).afterDraw)

end BinaryJoltQed.Piop.Composition.Epoch1
