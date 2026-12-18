import BinaryJoltQed.Piop.Hosted.Defs.NativeBatch

/-!
# Statements about host batches and the prefix

The statements that every host batch under mask 3 instantiates: the identities of
the host summand (its sum over the cube, its value at the final point, its degrees), the
completeness and soundness of `hostProtocol` as ArkLib defines them, the rejection of two
deferring members, and the same for the prefix of the second router batch. Each statement is a
`Prop`; its proof is in `BinaryJoltQed.Piop.Hosted.Proofs`.

Soundness is round-by-round soundness of the interactive protocol with uniform challenges. The
Fiat–Shamir transform, the hash sponge and grinding are outside these statements.

## Main statements

* `HostWithoutMembersEq`: without members, the host is the native batched reduction.
* `HostWithoutMembersHonestTranscript`: every honest host transcript without members decodes
  to an honest transcript of the native reduction.
* `ScheduledCodecRecovers`: the compressed round message of an honest round polynomial decodes
  back to it.
* `HostSumIdentity`: the host summand sums to the weighted input claims.
* `HostTerminalIdentity`: at the final point, the host summand is the weighted, idle-scaled sum
  of the parts' summands, which is what the terminal check compares.
* `HostTerminalValueEq`: with honest reports, the terminal check's expected value plus the
  deferred term is the host summand at the final point.
* `HostDegreeScheduleEq`: the degree schedule is the largest padded degree, and the host summand
  respects it.
* `HostComplete`, `HostRoundByRoundSound`, `HostKnowledgeSound`: ArkLib's completeness,
  round-by-round soundness and round-by-round knowledge soundness of `hostProtocol`.
* `HostAtMostOneDeferral`: the verifier rejects two deferring members.
* `PrefixSumIdentity`, `PrefixComplete`, `PrefixRoundByRoundSound`, `PrefixKnowledgeSound`:
  the prefix identities and the security of the batch with gathers.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Hosted

open scoped ENNReal
open Interactive Interaction OracleComp Sumcheck Verifier.Transcript
open Sumcheck.Impl.Representation (Message)

/-- **Without members, the host is the native batched reduction.** With no hosted member:
* the host has the native window's rounds, the degree schedule is the native one, the degree
  bound is the native maximum degree, and the host summand is the weighted sum of the native
  summands, with no idle selector;
* on every input, oracle data and transcript of `hostProtocol native members`, the verifier's
  checks all pass exactly when those of `nativeBatchedProtocol native` all pass on the
  corresponding transcript (`hostToNativeTranscript`, which decodes the compressed rounds and
  drops the empty member output block). The outputs agree after dropping the empty member output
  block, the host has no residual, and the output oracle data agree.
`HostWithoutMembersHonestTranscript` compares the messages that the honest provers send. -/
def HostWithoutMembersEq : Prop :=
  ∀ {O : OracleBundle} {shape : NativeShape} (native : NativePart O shape)
    (members : HostedMembers O []),
    (hostRounds shape [] = shape.rounds ∧
      (∀ round : Fin shape.rounds, degreeSchedule shape [] round = shape.degrees round) ∧
      hostDegreeBound shape [] = nativeMaxDegree shape ∧
      ∀ (weights : Fin (shape.claimCount + 0) → F128) (data : O.Data),
        hostPolynomial native members weights data =
          ∑ claim : Fin shape.claimCount,
            MvPolynomial.C (weights (Fin.castAdd 0 claim)) * native.summand claim data) ∧
    ∀ (claims : Fin shape.claimCount → F128) (data : O.Data)
      (transcript : OracleTranscript (hostProtocolSpec shape [])),
      ((hostProtocol native members claims).eval data transcript).1.all
          Choreo.VerifierCheck.holds =
        ((nativeBatchedProtocol native claims).eval data
          (hostToNativeTranscript shape claims transcript)).1.all Choreo.VerifierCheck.holds ∧
      withoutMemberOutputs shape ((hostProtocol native members claims).eval data transcript).2.1 =
        ((nativeBatchedProtocol native claims).eval data
          (hostToNativeTranscript shape claims transcript)).2.1 ∧
      ((hostProtocol native members claims).eval data transcript).2.1.2.2.2.2 = none ∧
      ((hostProtocol native members claims).eval data transcript).2.2 =
        ((nativeBatchedProtocol native claims).eval data
          (hostToNativeTranscript shape claims transcript)).2.2

/-- **Without members, every honest host transcript decodes to an honest native transcript.**
The input claims must be true for the attached oracle data because decoding recovers the
omitted linear coefficient from the running claim. For every possible honest run of the host,
the native prover sends the decoded round polynomials and the same final native values for
the same coefficient draw and round challenges. ArkLib's `Choreo.jointRun` runs both parties,
so the comparison includes the prover's messages even if the terminal check fails. -/
def HostWithoutMembersHonestTranscript : Prop :=
  ∀ {O : OracleBundle} {shape : NativeShape} (native : NativePart O shape)
    (members : HostedMembers O []) (claims : Fin shape.claimCount → F128) (data : O.Data),
    (claims, data) ∈ hostInputLanguage native members →
    ∀ hostRun ∈ support (Choreo.jointRun (hostProtocol native members) claims data ()),
      ∃ nativeRun ∈ support (Choreo.jointRun (nativeBatchedProtocol native) claims data ()),
        nativeRun.1 = hostToNativeTranscript shape claims hostRun.1

/-- **The scheduled codec recovers honest round polynomials.** For a round of degree $d$ with
$1 \le d \le$ `bound`, a round polynomial of degree at most $d$ decodes from its message and its
true claim, the sum of its values at $0$ and $1$, back to itself; and a polynomial of degree at
most `target` is unchanged as a message of degree bound `target` (`liftMessage`). -/
def ScheduledCodecRecovers : Prop :=
  (∀ (bound roundDegree : ℕ), 1 ≤ roundDegree → roundDegree ≤ bound →
    ∀ polynomial : Message F128 bound, polynomial.val.degree ≤ (roundDegree : WithBot ℕ) →
      (scheduledCodec bound roundDegree).decode (Rule.grid (![0, 1] : Fin 2 → F128))
          ((Rule.grid (![0, 1] : Fin 2 → F128)).apply polynomial)
          ((scheduledCodec bound roundDegree).encode polynomial) =
        polynomial) ∧
  ∀ (source target : ℕ) (polynomial : Message F128 source),
    polynomial.val.degree ≤ (target : WithBot ℕ) →
      (liftMessage target polynomial).val = polynomial.val

/-- **The host summand sums to the weighted input claims.** For all weights and oracle data, the
sum of the host summand over the Boolean cube of the host's rounds is the weighted sum of each
native summand's sum over the native window and each member's sum over its window. Each part's
sum appears once because its idle selector $\prod (1 - X_j)$ is $1$ at the vertex where every
idle coordinate is $0$ and $0$ at every other value of the idle coordinates. This is why the
combined input claim is a Sum-check claim about the host summand. -/
def HostSumIdentity : Prop :=
  ∀ {O : OracleBundle} {shape : NativeShape} {shapes : List MemberShape}
      (native : NativePart O shape) (members : HostedMembers O shapes)
      (weights : Fin (shape.claimCount + shapes.length) → F128) (data : O.Data),
    cubeSum (hostPolynomial native members weights data) =
      (∑ claim : Fin shape.claimCount,
          nativeWeight weights claim * cubeSum (native.summand claim data)) +
        ∑ member : Fin shapes.length,
          memberWeight weights member * cubeSum ((members member).summand data)

/-- **The host summand at the final point.** For all weights, oracle data and points $r$ of the
host's rounds, the host summand at $r$ is the sum, over the native claims and the members, of
coefficient times idle scale times the part's summand at the tail of $r$ of its window. With the
true reported values (`TermsAgree`), the terminal check's expected value plus the deferring
member's term is this sum (`HostTerminalValueEq`), so the check $s = e$ (or the residual
$s - e$) tests the final claim of the rounds.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal` -/
def HostTerminalIdentity : Prop :=
  ∀ {O : OracleBundle} {shape : NativeShape} {shapes : List MemberShape}
      (native : NativePart O shape) (members : HostedMembers O shapes)
      (weights : Fin (shape.claimCount + shapes.length) → F128) (data : O.Data)
      (point : Fin (hostRounds shape shapes) → F128),
    MvPolynomial.eval point (hostPolynomial native members weights data) =
      (∑ claim : Fin shape.claimCount,
          nativeWeight weights claim * idleScale (hostRounds shape shapes - shape.rounds) point *
            MvPolynomial.eval (tailPoint shape.rounds point) (native.summand claim data)) +
        ∑ member : Fin shapes.length,
          memberWeight weights member *
            idleScale (hostRounds shape shapes - (shapes.get member).windowLength) point *
            MvPolynomial.eval (tailPoint (shapes.get member).windowLength point)
              ((members member).summand data)

/-- **The terminal check on honest reports.** For all weights, oracle data and points $r$ of the
host's rounds, if the terminal terms are the summands (`TermsAgree`), then the value that the
terminal check expects from the true native values and the true member output claims, plus the
term of every deferring member (coefficient times idle scale times its summand at its point),
is the host summand at $r$. Each member's term reads its view of the host (`hostView`), so a
member that sends no output claim and reads the native values or another member's output claims
is covered. With at most one deferring member, the added term is the residual of
`hostOutputLanguage`.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal` -/
def HostTerminalValueEq : Prop :=
  ∀ {O : OracleBundle} {shape : NativeShape} {shapes : List MemberShape}
      (native : NativePart O shape) (members : HostedMembers O shapes),
    TermsAgree native members →
    ∀ (weights : Fin (shape.claimCount + shapes.length) → F128) (data : O.Data)
      (point : Fin (hostRounds shape shapes) → F128),
      expectedFinalValue native members weights point
          (native.values data (tailPoint shape.rounds point))
          (honestMemberOutputs shape members data point) +
        ∑ member : Fin shapes.length,
          (if (shapes.get member).defers then
            memberWeight weights member *
              idleScale (hostRounds shape shapes - (shapes.get member).windowLength) point *
              MvPolynomial.eval (tailPoint (shapes.get member).windowLength point)
                ((members member).summand data)
          else 0) =
        MvPolynomial.eval point (hostPolynomial native members weights data)

/-- **The degree schedule.** For every round $j$ of the host:
* every part's padded degree in round $j$ (its own degree inside its window, `1` for the idle
  selector before it) is at most `degreeSchedule shape shapes j`, and the schedule equals the
  padded degree of the native part or of some member, so it is the largest padded degree;
* the host summand has degree at most `degreeSchedule shape shapes j` in variable $j$, for all
  weights and oracle data, so each round polynomial fits the codec of its round.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostSchedule::new`,
`crates/binary-jolt-verifier/src/sumcheck.rs::degree_schedule` -/
def HostDegreeScheduleEq : Prop :=
  ∀ {O : OracleBundle} {shape : NativeShape} {shapes : List MemberShape}
      (native : NativePart O shape) (members : HostedMembers O shapes)
      (round : Fin (hostRounds shape shapes)),
    (paddedDegree (hostRounds shape shapes) shape.rounds shape.degrees round ≤
        degreeSchedule shape shapes round ∧
      ∀ member ∈ shapes,
        paddedDegree (hostRounds shape shapes) member.windowLength member.degrees round ≤
          degreeSchedule shape shapes round) ∧
    (degreeSchedule shape shapes round =
        paddedDegree (hostRounds shape shapes) shape.rounds shape.degrees round ∨
      ∃ member ∈ shapes, degreeSchedule shape shapes round =
        paddedDegree (hostRounds shape shapes) member.windowLength member.degrees round) ∧
    ∀ (weights : Fin (shape.claimCount + shapes.length) → F128) (data : O.Data),
      (hostPolynomial native members weights data).degreeOf round ≤
        degreeSchedule shape shapes round

/-- **Completeness of a host batch**, ArkLib's completeness with error `0`, for every challenge
oracle: from true input claims (`hostInputLanguage`), the honest prover makes the verifier accept
and the output claims are true (`hostOutputLanguage`). The premises are what Rust requires of a
host beyond the well-formedness of its shapes (a nonempty native window and positive degrees,
fields of `NativeShape` and `MemberShape`): at most one member defers, and the terminal terms
are the summands (`TermsAgree`), which each batch proves for its parts. -/
def HostComplete : Prop :=
  ∀ {O : OracleBundle} {shape : NativeShape} {shapes : List MemberShape}
      (native : NativePart O shape) (members : HostedMembers O shapes),
    TermsAgree native members → deferralCount shapes ≤ 1 →
    ∀ oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (hostProtocolSpec shape shapes)),
      (Choreo.oracleReduction (hostProtocol native members)).completeness oracle
        {pair | pair.1 ∈ hostInputLanguage native members}
        {pair | pair.1 ∈ hostOutputLanguage native members} 0

/-- **Round-by-round soundness of a host batch.** The verifier of `hostProtocol` with uniform
challenges is round-by-round sound from `hostInputLanguage` to `hostOutputLanguage`, with the
error of each challenge given by `hostRbrError`: $1/q$ for the coefficients and $d_j/q$ for round
$j$ of degree $d_j$. Informally: if some input claim is false, the verifier accepts with true
output claims (true native values, true member outputs, and a true residual for a deferring
member) only after a bad challenge. The premise is that of `HostComplete` other than the
deferral count, which the verifier checks. -/
def HostRoundByRoundSound : Prop :=
  ∀ {O : OracleBundle} {shape : NativeShape} {shapes : List MemberShape}
      (native : NativePart O shape) (members : HostedMembers O shapes),
    TermsAgree native members →
    (Choreo.oracleVerifier (hostProtocol native members)).rbrSoundness
      (hostInputLanguage native members) (hostOutputLanguage native members)
      (hostRbrError shape shapes)

/-- **Round-by-round knowledge soundness of a host batch**, with the uniform challenges and
errors of `HostRoundByRoundSound`, and the input and output relations given by the languages
with an empty auxiliary witness (`Unit`): the oracles are attached to every claim, so there is
nothing left to extract, as for Spartan's outer Sum-check. -/
def HostKnowledgeSound : Prop :=
  ∀ {O : OracleBundle} {shape : NativeShape} {shapes : List MemberShape}
      (native : NativePart O shape) (members : HostedMembers O shapes),
    TermsAgree native members →
    (Choreo.oracleVerifier (hostProtocol native members)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ hostInputLanguage native members)
      (fun _ _ output (_ : Unit) => output ∈ hostOutputLanguage native members)
      (hostRbrError shape shapes)

/-- **Two deferring members are rejected.** If two or more members defer their final claim, some
check of the verifier of `hostProtocol` fails on every input, oracle data and transcript, as
`check_terminal` rejects them.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal` -/
def HostAtMostOneDeferral : Prop :=
  ∀ {O : OracleBundle} {shape : NativeShape} {shapes : List MemberShape}
      (native : NativePart O shape) (members : HostedMembers O shapes),
    2 ≤ deferralCount shapes →
    ∀ (claims : Fin (shape.claimCount + shapes.length) → F128) (data : O.Data)
      (transcript : OracleTranscript (hostProtocolSpec shape shapes)),
      ((hostProtocol native members claims).eval data transcript).1.all
        Choreo.VerifierCheck.holds = false

/-- **The identities of the prefix.** For an exit inside the native window, all weights and
oracle data:
* the prefix summand sums over the cube of the `exit` prefix variables to the weighted native
  claims plus the weighted members' claims;
* at every prefix point `head`, the prefix summand is the sum of the native continuation
  `prefixTailPolynomial` over the remaining cube, the honest exit value
  $c_{\mathrm{native}}$, plus the weighted members' summands at `head`. Hence the residual
  $c_{\mathrm{prefix}} - c_{\mathrm{native}}$ is the members' weighted claim at the prefix
  point;
* the native continuation at the remaining point `tail` is the weighted sum of the native
  summands at the native point.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def PrefixSumIdentity : Prop :=
  ∀ {O : OracleBundle} {shape : NativeShape} {shapes : List MemberShape}
      (native : NativePart O shape) (members : HostedMembers O shapes) (exit : ℕ),
    exit ≤ shape.rounds →
    ∀ (weights : Fin (shape.claimCount + shapes.length) → F128) (data : O.Data),
      cubeSum (prefixHeadPolynomial native members exit weights data) =
          (∑ claim : Fin shape.claimCount,
              nativeWeight weights claim * cubeSum (native.summand claim data)) +
            ∑ member : Fin shapes.length,
              memberWeight weights member *
                cubeSum (prefixMemberPolynomial exit (members member) data) ∧
        ∀ (head : Fin exit → F128),
          MvPolynomial.eval head (prefixHeadPolynomial native members exit weights data) =
              cubeSum (prefixTailPolynomial native shapes exit weights head data) +
                ∑ member : Fin shapes.length, memberWeight weights member *
                  MvPolynomial.eval head (prefixMemberPolynomial exit (members member) data) ∧
            ∀ tail : Fin (shape.rounds - exit) → F128,
              MvPolynomial.eval tail (prefixTailPolynomial native shapes exit weights head data) =
                ∑ claim : Fin shape.claimCount, nativeWeight weights claim *
                  MvPolynomial.eval (prefixPoint exit head tail) (native.summand claim data)

/-- **Completeness of the prefix**, ArkLib's completeness with error `0`, for every challenge
oracle: from true input claims (`hostInputLanguage`), the honest prover makes the verifier accept
and the native values, the exit value and the residual are true (`prefixOutputLanguage`).
The prefix needs at least one member, and all members must leave at the same round strictly
inside the native window (`PrefixShape`). The terminal check needs the native terms to agree
with the native summands. -/
def PrefixComplete : Prop :=
  ∀ {O : OracleBundle} {shape : NativeShape} {shapes : List MemberShape}
      (native : NativePart O shape) (members : HostedMembers O shapes) (exit : ℕ),
    PrefixShape shape shapes exit → NativeTermsAgree native →
    ∀ oracle : StatefulOracle unifSpec
        (challengeSpec oracleRoles (prefixProtocolSpec shape shapes exit)),
      (Choreo.oracleReduction (prefixProtocol native members exit)).completeness oracle
        {pair | pair.1 ∈ hostInputLanguage native members}
        {pair | pair.1 ∈ prefixOutputLanguage native members exit} 0

/-- **Round-by-round soundness of the prefix.** The verifier of `prefixProtocol` with uniform
challenges is round-by-round sound from `hostInputLanguage` to `prefixSoundnessOutputLanguage`.
If an input claim is false, acceptance with true native values and a true residual requires a
bad challenge, whatever exit value the prover sends. The native terms must agree with the
summands for the terminal check to test the final claim. For field size $q$, `prefixRbrError`
charges $1/q$ for the coefficients and $d_j/q$ for prefix round $j$ of degree $d_j$. Each
remaining round tests the exit claim at cost $d/q$, where $d$ is the native maximum degree. -/
def PrefixRoundByRoundSound : Prop :=
  ∀ {O : OracleBundle} {shape : NativeShape} {shapes : List MemberShape}
      (native : NativePart O shape) (members : HostedMembers O shapes) (exit : ℕ),
    NativeTermsAgree native →
    letI := Choreo.HasUniformChallenges.sampleableOracle (prefixProtocolSpec shape shapes exit)
    (Choreo.oracleVerifier (prefixProtocol native members exit)).rbrSoundness
      (hostInputLanguage native members) (prefixSoundnessOutputLanguage native members exit)
      (prefixRbrError shape shapes exit)

/-- **Round-by-round knowledge soundness of the prefix**, ArkLib's
`rbrKnowledgeSoundness`, with the uniform challenges and errors of
`PrefixRoundByRoundSound`, and the input and output relations given by `hostInputLanguage` and
`prefixSoundnessOutputLanguage` with an empty auxiliary witness (`Unit`), as for
`HostKnowledgeSound`. The same premise on the native terms lets the tail test the exit. -/
def PrefixKnowledgeSound : Prop :=
  ∀ {O : OracleBundle} {shape : NativeShape} {shapes : List MemberShape}
      (native : NativePart O shape) (members : HostedMembers O shapes) (exit : ℕ),
    NativeTermsAgree native →
    letI := Choreo.HasUniformChallenges.sampleableOracle (prefixProtocolSpec shape shapes exit)
    (Choreo.oracleVerifier (prefixProtocol native members exit)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ hostInputLanguage native members)
      (fun _ _ output (_ : Unit) => output ∈ prefixSoundnessOutputLanguage native members exit)
      (prefixRbrError shape shapes exit)

end BinaryJoltQed.Piop.Hosted
