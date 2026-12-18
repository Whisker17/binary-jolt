import BinaryJoltQed.Piop.Composition.Configured.Proofs.Agreement
import BinaryJoltQed.Piop.Composition.Configured.Proofs.PolicyComplete

/-!
# Completeness under a capacity policy at mask 3

The configured and mask-3 reductions agree on the same admitted shape. The
specialization preserves the policy, committed sheets and challenge oracle.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction PFunctor.FreeM Spec

/-- For RV64IM_Zicclsm, every honest representation of a Sail run with the
matching policy header gives zero completeness error under the ideal sampler.
The policy can reserve unused integer classes and crossing families.
`crates/binary-jolt-prover/src/family/capacity.rs::CapacityPolicy::capacity`
`crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::prepare_with_ram` -/
theorem binaryJolt_complete_of_policy (policy : CapacityPolicy) (shape : Shape)
    (mask : shape.configuration.mask = 3)
    (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (binaryJoltSpec shape mask))) :
    (binaryJoltReduction shape mask).completeness oracle
      {input | Policy.Input policy input.1.1 input.2} Set.univ 0 := by
  have configured := Configured.binaryJolt_complete_of_policy policy shape
    (Configured.inScope_of_mask mask) oracle
  rwa [Configured.binaryJoltReduction_eq shape mask] at configured

/-- The default policy recovers the original mask-3 statement on exactly the same inputs.
`crates/binary-jolt-prover/src/family/capacity.rs::CapacityRule::round` -/
theorem binaryJolt_complete_ladder : BinaryJoltComplete := by
  intro shape mask oracle
  simpa only [Policy.input_ladder] using binaryJolt_complete_of_policy .ladder shape mask oracle

end BinaryJoltQed.Piop.Composition
