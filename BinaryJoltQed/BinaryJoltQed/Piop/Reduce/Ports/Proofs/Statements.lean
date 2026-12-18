import BinaryJoltQed.Piop.Reduce.Ports.Proofs.CarryPath
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.CubeSums
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.DecodeChecks
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.EndpointSums
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.MemberTerms
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Parameters
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.PortTensor

/-!
# Proofs of the statements about the straddle port reductions

The proofs of `BinaryJoltQed.Piop.Reduce.Ports.Statements`.

## Main definitions

The propositions are in `BinaryJoltQed.Piop.Reduce.Ports.Statements`.

## Main results

* `parameter_complete`: `ParameterComplete`.
* `parameter_round_by_round_sound`: `ParameterRoundByRoundSound`.
* `parameter_knowledge_sound`: `ParameterKnowledgeSound`.
* `port_member_terms_agree`: `PortMemberTermsAgree`.
* `head_lane_degree_eq`: `HeadLaneDegreeEq`.
* `port_member_degrees_respected`: `PortMemberDegreesRespected`.
* `port_terms_after_records`: `PortTermsAfterRecords`.
* `batch_input_iff`: `BatchInputIff`.
* `port_claims_hold_iff`: `PortClaimsHoldIff`.
* `port_claims_true`: `PortClaimsTrue`.
* `port_members_positive_degrees`: `PortMembersPositiveDegrees`.
* `port_members_no_deferral`: `PortMembersNoDeferral`.
* `records_decode_iff`: `RecordsDecodeIff`.
* `pointer_reads_of_decodes`: `PointerReadsOfDecodes`.
* `link_count_sum_eq`: `LinkCountSumEq`.
* `straddle_count_of_link_count`: `StraddleCountOfLinkCount`.
* `link_table_sum_eq`: `LinkTableSumEq`.
* `router_sums_eq`: `RouterSumsEq`.
* `link_table_identity_iff`: `LinkTableIdentityIff`.
* `record_key_of_decodes`: `RecordKeyOfDecodes`.
* `delta_form_eq_increment`: `DeltaFormEqIncrement`.
* `port_write_sum_eq`: `PortWriteSumEq`.
* `port_read_sums_eq`: `PortReadSumsEq`.
* `port_read_claims_iff`: `PortReadClaimsIff`.
* `port_write_claims_iff`: `PortWriteClaimsIff`.
* `write_shares_keep_protected`: `WriteSharesKeepProtected`.
-/

namespace BinaryJoltQed.Piop.Reduce.Ports

/-- The parameter phase is complete with error `0`. -/
theorem parameter_complete : ParameterComplete := deriveComplete

/-- The parameter phase is round-by-round sound with the ledger error. -/
theorem parameter_round_by_round_sound : ParameterRoundByRoundSound := deriveSound allBounds

/-- The parameter phase is round-by-round knowledge sound with the ledger error. -/
theorem parameter_knowledge_sound : ParameterKnowledgeSound :=
  deriveKnowledge parameter_round_by_round_sound

/-- The port members' terms are their summands. -/
theorem port_member_terms_agree : PortMemberTermsAgree := by
  intro O g reads v u draws shape native
  have he : reads = pointerReads g := by
    funext f
    cases reads f
    rfl
  subst reads
  intro i _
  exact deriveTerms family_terminals g v u draws native [] i (Nat.zero_le _)

/-- Only the low RAM digit uses the lane coordinate. -/
theorem head_lane_degree_eq : HeadLaneDegreeEq := laneDegree

/-- The raw summands satisfy the formal degree bounds in every round. -/
theorem port_member_degrees_respected : PortMemberDegreesRespected := allBounds

/-- Every port terminal reads its family block after the earlier record members. -/
theorem port_terms_after_records : PortTermsAfterRecords := deriveTerms family_terminals

/-- The host requires precisely the earlier claims and the parameter output claims. -/
theorem batch_input_iff : BatchInputIff := deriveBatch

/-- The tensor claims hold exactly when all reported port outputs are correct. -/
theorem port_claims_hold_iff : PortClaimsHoldIff := deriveHold tensor_value

/-- The honest family outputs give true tensor claims on the committed bits. -/
theorem port_claims_true : PortClaimsTrue := by
  intro O admitted g view placement input draws shape native preceding data hb claims output hout
  apply (port_claims_hold_iff placement input draws shape preceding data hb output).mpr
  exact fun i _ => hout.2.1 i

/-- Every round of every port member has positive degree. -/
theorem port_members_positive_degrees : PortMembersPositiveDegrees := by
  intro O g reads view input draws member _
  exact member.degrees_pos

/-- No port member defers its final claim. -/
theorem port_members_no_deferral : PortMembersNoDeferral := by
  intro O g reads view input draws
  rw [Hosted.deferralCount, List.length_eq_zero_iff, List.filter_eq_nil_iff]
  intro shape h
  obtain ⟨c, hc, rfl⟩ := List.mem_map.mp h
  obtain ⟨f, _, hf⟩ := List.mem_flatMap.mp hc
  obtain ⟨entry, _, rfl⟩ := List.mem_map.mp hf
  simp [hostedClaim]

/-- The flag, pointer and overflow identities characterize decodable tables. -/
theorem records_decode_iff : RecordsDecodeIff := deriveDecode overflow_check

/-- The encoded digits give the cycle, aligned address and two RAM weights. -/
theorem pointer_reads_of_decodes : PointerReadsOfDecodes := decoded_reads

/-- The link count sums the selected cycle reads. -/
theorem link_count_sum_eq : LinkCountSumEq := countSum

/-- The straddle records have the parity of the straddle indicator. -/
theorem straddle_count_of_link_count : StraddleCountOfLinkCount :=
  deriveParity pointer_reads_of_decodes link_count_sum_eq

/-- The link table sums the weighted record keys. -/
theorem link_table_sum_eq : LinkTableSumEq := keySum

/-- The two link sums evaluate the router weights and the record link sum. -/
theorem router_sums_eq : RouterSumsEq :=
  deriveRouter pointer_reads_of_decodes weightsSum link_table_sum_eq

/-- The link, comparison and output equations characterize record agreement and store results. -/
theorem link_table_identity_iff : LinkTableIdentityIff := deriveLink deriveDelta

/-- The link key of a decoded record is its kind code, address lift and value lift. -/
theorem record_key_of_decodes : RecordKeyOfDecodes := deriveKey pointer_reads_of_decodes

/-- The increment form of a decoded store is its increment. -/
theorem delta_form_eq_increment : DeltaFormEqIncrement := deriveDelta

/-- `PortWrite_P` sums the write shares. -/
theorem port_write_sum_eq : PortWriteSumEq := writeSum

/-- The two read sums evaluate the comparison target and folded read endpoint. -/
theorem port_read_sums_eq : PortReadSumsEq := deriveReadSums oldSum accessSum

/-- The read claims compare the decoded old words at the addresses the records name. -/
theorem port_read_claims_iff : PortReadClaimsIff :=
  deriveReadClaims pointer_reads_of_decodes oldSum accessSum selector_live old_live

/-- Varying the protection coefficient separates the two write endpoints. -/
theorem port_write_claims_iff : PortWriteClaimsIff := deriveWriteClaims port_write_sum_eq

/-- Authenticated write shares keep the protected words. -/
theorem write_shares_keep_protected : WriteSharesKeepProtected :=
  deriveProtected pointer_reads_of_decodes delta_form_eq_increment selector_live

end BinaryJoltQed.Piop.Reduce.Ports
