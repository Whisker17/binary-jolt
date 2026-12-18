import BinaryJoltQed.Piop.Integer.Bridge.Defs.Coverage
import BinaryJoltQed.Piop.Router.Cycles.Defs.Interface
import BinaryJoltQed.Piop.Router.Slots.Defs.Gathers

/-!
# From coverage registration to the router cycle claims

Coverage supplies one value per source. Its membership point and coefficients determine
the weights of those same sources in both router batches. The slot batch sends the native
exit value once. The cycle batch needs only the residual and the gather coefficients at the
word-bit coordinates of the native point.

## Main definitions

* `projectConfiguredInput` and `updateConfiguredOutput` read and extend the interface record.
* `coverageWeights` and `coverageGathers` build the hosted members from the coverage draws.
* `nativeOutput`, `pendingClaim` and `cycleInput` read the claims for the cycle batch.
* `honestGatheredOutputLanguage` includes the equation for the native exit value.

## Main results

`Statements.lean` states the agreement with coverage and the pending cycle language, and
completeness for the honest exit value.

## References

* `crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`
* `crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Slots

open Interactive Integer.Bridge
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

variable {admitted : Admitted} {bundle : OracleBundle}

/-- The outer point and three factor values as stored before the slot batch. -/
abbrev OuterClaims (admitted : Admitted) :=
  SpartanOuter.FixedCoordinates admitted 0 × F128 × F128 × F128

/-- Read the outer claims and the coverage values in source order. With no gather the
projection reads only the outer claims.
`crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::from_upstream` -/
def projectConfiguredInput (admitted : Admitted) {Record : Type}
    (outer : Record → OuterClaims admitted) (record : Record) :
    (shapes : List Hosted.MemberShape) → (Fin shapes.length → F128) →
      ConfiguredInput admitted shapes
  | [], _ => projectInput admitted outer record
  | _ :: _, values => ⟨projectInput admitted outer record, values⟩

/-- Keep the whole preceding record, including the coverage draws that the cycle gather
uses to reconstruct its weights. -/
def updateConfiguredOutput {Record : Type} (record : Record) (shapes : List Hosted.MemberShape)
    (output : ConfiguredOutput admitted shapes) : Record × ConfiguredOutput admitted shapes :=
  (record, output)

/-- The five native folds and their common point, whether or not a prefix ran. -/
def nativeOutput (domain : TraceDomain) :
    (shapes : List Hosted.MemberShape) → ConfiguredOutput domain shapes → Output domain
  | [], output => output
  | _ :: _, output => output.toOutput

/-- The pending cycle claim when a prefix ran. Without a prefix the cycle batch adds no
gather member.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def pendingClaim (admitted : Admitted) :
    (shapes : List Hosted.MemberShape) → ConfiguredOutput admitted shapes →
      Option (PendingCycleClaim shapes.length)
  | [], _ => none
  | _ :: _, output => some output.pending

/-- The native input of the cycle batch. The five folds use the order of its members.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::Inputs` -/
def cycleInput (admitted : Admitted) (shapes : List Hosted.MemberShape)
    (output : ConfiguredOutput admitted shapes) : Cycles.Input admitted :=
  let native := nativeOutput admitted shapes output
  ⟨native.input.cyclePoint, native.claims.slotPoint, native.claims.folds ∘ routerAt⟩

/-- The public weights of the registered sources at the membership point and coefficients
of this coverage output.
`crates/binary-jolt-verifier/src/bitz/bridge/verify.rs::combine_gathers` -/
def coverageWeights (view : BridgeView bundle)
    (registration : Registration view.logRecords view.sourceCount)
    (coverage : CoverageOutput view.logRecords view.sourceCount registration.endpointCount) :=
  gatherWeight registration view.live coverage.membershipPoint coverage.coefficients

/-- The members of the slot prefix, one per source with the weights from coverage. -/
def coverageGathers (view : BridgeView bundle)
    (registration : Registration view.logRecords view.sourceCount)
    (coverage : CoverageOutput view.logRecords view.sourceCount registration.endpointCount) :
    Gathers bundle (gatherShapes view.sourceCount) :=
  gatherMembers view (coverageWeights view registration coverage)

/-- Read the gather values from the same record as the outer claims. The shape list has
one entry per source, so the cast preserves the source order. -/
def inputOfCoverage (admitted : Admitted) {Record : Type} (outer : Record → OuterClaims admitted)
    {logRecords sourceCount endpointCount : ℕ}
    (coverage : Record → CoverageOutput logRecords sourceCount endpointCount) (record : Record) :
    ConfiguredInput admitted (gatherShapes sourceCount) :=
  projectConfiguredInput admitted outer record (gatherShapes sourceCount)
    ((coverage record).gatherValues ∘ Fin.cast List.length_replicate)

/-- Index the pending coefficients by source for the cycle gather. The word-bit point
and residual are unchanged.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::PendingCycleClaim` -/
def pendingOfCoverage (admitted : Admitted) (sourceCount : ℕ)
    (output : ConfiguredOutput admitted (gatherShapes sourceCount)) :
    Option (PendingCycleClaim sourceCount) :=
  (pendingClaim admitted (gatherShapes sourceCount) output).map fun pending =>
    ⟨pending.bitPoint, pending.alphas ∘ Fin.cast List.length_replicate.symm, pending.residual⟩

/-- The honest prefix output includes the weighted sum of the eleven remaining native
coordinates. The cycle batch checks only the pending claim, so its input language omits
this exit equation.
`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_prefix` -/
def honestGatheredOutputLanguage {domain : TraceDomain} (routing : NativeRouting domain bundle)
    {shapes : List Hosted.MemberShape} (gathers : Gathers bundle shapes) :
    Set (GatheredOutput domain shapes.length × bundle.Data) :=
  {claim | (claim.1, claim.2) ∈ gatheredOutputLanguage routing gathers ∧
    claim.1.exitValue = Hosted.cubeSum (Hosted.prefixTailPolynomial
      (slotsNative routing claim.1.input.input claim.1.claims.laneCoefficients) shapes wordBits
      (Fin.append (fun _ => claim.1.claims.batchingCoefficient) claim.1.alphas)
      claim.1.prefixPoint claim.2)}

end BinaryJoltQed.Piop.Router.Slots
