import BinaryJoltQed.Piop.Integer.Defs.HostedReplay

/-!
# Replay agreement for the integer members of shared Sum-check batches

Acceptance determines the consumed challenges, terminal values and any deferred residual.
The claims still need authentication by the later stages.

## Main definitions

* `HostReplayRefines` covers the sparse checks, auxiliary reduction, cycle gathers and records.
* `PrefixReplayRefines` covers the slot gathers through the native exit and remaining rounds.

## Main results

The proofs are in `Piop/Integer/Proofs/HostedReplay.lean`.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Hosted Verifier.Transcript

/-- **An accepting host replay passes every interactive check with the same terminal
values and residual.** Replay consumes the coefficients and then the host point. The statement
also covers a host without members and a member whose window has zero rounds. In the latter
case the host still checks its contribution with every idle selector.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal` -/
def HostReplayRefines : Prop :=
  ∀ (oracles : OracleBundle) (shape : NativeShape) (shapes : List MemberShape)
    (native : NativePart oracles shape) (members : HostedMembers oracles shapes)
    (claims : Fin (shape.claimCount + shapes.length) → F128) (messages : HostMessages shape shapes)
    (challenges unused : List F128) (output : HostOutput shape shapes) (data : oracles.Data),
    (runHost native members claims messages).runReplay challenges = .ok (output, unused) →
    challenges = List.ofFn output.2.1 ++ List.ofFn output.1 ++ unused ∧
    let evaluation := (hostProtocol native members claims).eval data (hostTranscript messages output)
    (∀ check ∈ evaluation.1, check.holds = true) ∧ evaluation.2 = (output, data)

/-- **An accepting prefix replay preserves the absorbed native exit and pending residual.**
Its point lists the shared rounds before the remaining native rounds. With no gather the
verifier uses the ordinary host. Acceptance here implies a nonempty member list.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def PrefixReplayRefines : Prop :=
  ∀ (oracles : OracleBundle) (shape : NativeShape) (shapes : List MemberShape)
    (native : NativePart oracles shape) (members : HostedMembers oracles shapes) (exit : ℕ)
    (claims : Fin (shape.claimCount + shapes.length) → F128)
    (messages : PrefixMessages shape shapes exit) (challenges unused : List F128)
    (output : PrefixOutput shape shapes) (data : oracles.Data),
    (runPrefix native shapes exit claims messages).runReplay challenges = .ok (output, unused) →
    0 < shapes.length ∧ output.2.2.2.1 = messages.exitValue ∧
    challenges = List.ofFn output.2.1 ++ List.ofFn output.1 ++ unused ∧
    let evaluation := (prefixProtocol native members exit claims).eval data
      (prefixTranscript exit messages output)
    (∀ check ∈ evaluation.1, check.holds = true) ∧ evaluation.2 = (output, data)

end BinaryJoltQed.Piop.Integer
