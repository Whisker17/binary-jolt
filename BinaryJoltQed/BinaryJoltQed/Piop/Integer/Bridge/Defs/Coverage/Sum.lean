import BinaryJoltQed.Piop.Integer.Bridge.Defs.Coverage

/-!
# The epoch-1 output of coverage registration

In epoch 1 every gather of every provider shares the slot prefix's single coefficient $\alpha$,
so the later batches check only the sum of M's gathers, never one gather on its own. Coverage
registration therefore promises only that the gather values sum to the sum of the gathers'
weighted claims (`coverageSumLanguage`). The registration itself is unchanged: the same point
$\tau$, the same membership claims and the same coefficients.

A false endpoint or a failed membership still survives only with the errors of
`coverageRbrError`. The sum of the gather discrepancies is
$\sum_e c_e\,(v_e - \langle \omega_e, V \rangle)$ over all registered claims, one linear
combination in the fresh coefficients.

## Main definitions

* `coverageResidual`: the sum over sources of the gather value minus the gather's weighted claim.
* `coverageSumLanguage`: the outputs whose residual is zero.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open Interactive Verifier.Transcript

variable {O : OracleBundle}

/-- **The coverage residual** of an output: the sum over sources of the gather value minus the
gather's weighted claim on its virtual source.
`crates/binary-jolt-verifier/src/bitz/bridge/verify.rs::combine_gathers` -/
def coverageResidual (view : BridgeView O)
    (output : CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount)
    (data : O.Data) : F128 :=
  ∑ source, (output.gatherValues source -
    virtualClaim
      (gatherWeight view.registration view.live output.membershipPoint output.coefficients source)
      (view.virtualSource source data))

/-- **The epoch-1 true outputs of coverage registration**: the gather values sum to the gathers'
weighted claims. This replaces the per-source equality of `coverageOutputLanguage`, because the
slot prefix mixes all gathers with one coefficient.
`crates/binary-jolt-verifier/src/bitz/bridge/slots.rs::draw_mix` -/
def coverageSumLanguage (view : BridgeView O) :
    Set (CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount × O.Data) :=
  {output | coverageResidual view output.1 output.2 = 0}

end BinaryJoltQed.Piop.Integer.Bridge
