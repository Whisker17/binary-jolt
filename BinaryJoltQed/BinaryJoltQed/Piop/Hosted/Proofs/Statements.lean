import BinaryJoltQed.Piop.Hosted.Proofs.Host
import BinaryJoltQed.Piop.Hosted.Proofs.Prefix
import BinaryJoltQed.Piop.Hosted.Proofs.Transcript

/-!
# Proofs of the statements about host batches and the prefix

Each theorem here proves the statement of the same name in
`BinaryJoltQed.Piop.Hosted.Statements`.

## Main statements

* `host_without_members_eq`, `host_without_members_honest_transcript`, `scheduled_codec_recovers`:
  without members, the host is the native batched reduction.
* `host_sum_identity`, `host_terminal_identity`, `host_terminal_value_eq`,
  `host_degree_schedule_eq`: the identities of the host summand.
* `host_complete`, `host_round_by_round_sound`, `host_knowledge_sound`,
  `host_at_most_one_deferral`: the security of `hostProtocol`.
* `prefix_sum_identity`, `prefix_complete`, `prefix_round_by_round_sound`,
  `prefix_knowledge_sound`: the prefix.
-/

namespace BinaryJoltQed.Piop.Hosted

/-- Without members, the host is the native batched reduction. -/
theorem host_without_members_eq : HostWithoutMembersEq := withoutMembers

/-- On true inputs, every honest host transcript without members decodes to an honest native
transcript with the same challenges and reported values. -/
theorem host_without_members_honest_transcript : HostWithoutMembersHonestTranscript :=
  withoutMembersHonest codecRecovers hostDegree

/-- The scheduled codec recovers honest round polynomials. -/
theorem scheduled_codec_recovers : ScheduledCodecRecovers := codecRecovers

/-- The host summand sums to the weighted input claims. -/
theorem host_sum_identity : HostSumIdentity := hostSum

/-- At the final point, the host summand is the weighted, idle-scaled sum of the parts. -/
theorem host_terminal_identity : HostTerminalIdentity := hostTerminal

/-- With honest reports, the expected value plus the deferred term is the host summand. -/
theorem host_terminal_value_eq : HostTerminalValueEq := hostTerminalValue

/-- The degree schedule is the largest padded degree, and the host summand respects it. -/
theorem host_degree_schedule_eq : HostDegreeScheduleEq := hostDegree

/-- A host batch is complete with error zero. -/
theorem host_complete : HostComplete := by
  intro O shape shapes native members agree count oracle
  exact ((hostSecure native members agree).complete count).completeness oracle

/-- A host batch is round-by-round sound with the errors of `hostRbrError`. -/
theorem host_round_by_round_sound : HostRoundByRoundSound := by
  intro O shape shapes native members agree
  exact (hostSecure native members agree).sound

/-- A host batch is round-by-round knowledge sound with an empty auxiliary witness. -/
theorem host_knowledge_sound : HostKnowledgeSound := by
  intro O shape shapes native members agree
  exact Interactive.Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (host_round_by_round_sound native members agree)

/-- The verifier of a host batch rejects two deferring members. -/
theorem host_at_most_one_deferral : HostAtMostOneDeferral := rejectDeferrals

/-- The identities of the prefix summand and its continuation. -/
theorem prefix_sum_identity : PrefixSumIdentity := prefixSum

/-- The prefix is complete with error zero. -/
theorem prefix_complete : PrefixComplete := by
  intro O shape shapes native members exit hs agree oracle
  exact ((prefixSecure native members exit hs agree).complete trivial).completeness oracle

/-- The prefix is round-by-round sound with the errors of `prefixRbrError`. -/
theorem prefix_round_by_round_sound : PrefixRoundByRoundSound := by
  intro O shape shapes native members exit agree
  by_cases hs : PrefixShape shape shapes exit
  · exact (prefixSecure native members exit hs agree).sound
  · exact soundOfRejects (s := prefixProtocol native members exit)
      (prefixRejects native members exit hs)

/-- Round-by-round knowledge soundness of the prefix. -/
theorem prefix_knowledge_sound : PrefixKnowledgeSound := by
  intro O shape shapes native members exit agree
  exact Interactive.Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (prefix_round_by_round_sound native members exit agree)

end BinaryJoltQed.Piop.Hosted
