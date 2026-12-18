import BinaryJoltQed.Piop.Integer.Records.Statements
import BinaryJoltQed.Piop.Integer.Records.Proofs.Sparse.Claims
import BinaryJoltQed.Piop.Integer.Records.Proofs.Sparse.Comparison
import BinaryJoltQed.Piop.Integer.Records.Proofs.Sparse.Host
import BinaryJoltQed.Piop.Integer.Records.Proofs.Sparse.Registration

/-!
# Proofs of the sparse-member statements

This file proves the claims, endpoint relations and degree schedules of the sparse prologue's members, stated in `Piop/Integer/Records/Statements.lean`.

## Main definitions

The statements are in `Piop/Integer/Records/Statements.lean`.

## Main results

* `comparisonMember_claim_iff`: `ComparisonMemberClaimIff`.
* `decoderMember_cubeSum`: `DecoderMemberCubeSum`.
* `signExtensionClaim_iff`: `SignExtensionClaimIff`.
* `auxiliaryMember_claimHolds`: `AuxiliaryMemberClaimHolds`.
* `sparseMembers_terminalMatch`: `SparseMembersTerminalMatch`.
* `sparseMembers_degreesBounded`: `SparseMembersDegreesBounded`.
* `comparison_endpoint_order`: `ComparisonEndpointOrder`.
* `sparse_host_exists`: `SparseHostExists`.
* `sparse_host_input_iff`: `SparseHostInputIff`.
* `sparse_registration_iff`: `SparseRegistrationIff`.
-/

namespace BinaryJoltQed.Piop.Integer.Records

/-- A comparison member's claim holds for all challenges exactly when the comparison holds. -/
theorem comparisonMember_claim_iff : ComparisonMemberClaimIff := by
  exact SparseProof.comparison_test

/-- A decoder member sums to the coefficient-weighted honest projections. -/
theorem decoderMember_cubeSum : DecoderMemberCubeSum := by
  exact SparseProof.decoder_sum

/-- A sign-extension claim vanishes for all challenges exactly when every destination word is sign-extended. -/
theorem signExtensionClaim_iff : SignExtensionClaimIff := by
  exact SparseProof.sign_test

/-- The auxiliary member's claim holds when the auxiliary claims do. -/
theorem auxiliaryMember_claimHolds : AuxiliaryMemberClaimHolds := by
  exact SparseProof.auxiliary_sum

/-- Every member's terminal is its summand at the endpoints. -/
theorem sparseMembers_terminalMatch : SparseMembersTerminalMatch := by
  intro shape wf input sources draws member hm
  exact (SparseProof.member_properties wf input sources draws member hm).1

/-- Every member's summand meets its degree schedule. -/
theorem sparseMembers_degreesBounded : SparseMembersDegreesBounded := by
  intro shape wf input sources draws member hm
  exact (SparseProof.member_properties wf input sources draws member hm).2

/-- The comparison report has seven values plus the sign for the signed target only. -/
theorem comparison_endpoint_order : ComparisonEndpointOrder := by
  exact SparseProof.ordered

/-- The sparse summands give hosted members with the prescribed shapes and terminal checks. -/
theorem sparse_host_exists : SparseHostExists := by
  exact SparseProof.host_exists

/-- The true member input claims are exactly the sparse Sum-check claims. -/
theorem sparse_host_input_iff : SparseHostInputIff := by
  exact SparseProof.input_iff

/-- Registration holds exactly for honest reports and vanishing sign-extension claims. -/
theorem sparse_registration_iff : SparseRegistrationIff := by
  exact SparseProof.registration

end BinaryJoltQed.Piop.Integer.Records
