import BinaryJoltQed.Piop.Integer.Bridge.Defs.Configured.Straddle
import BinaryJoltQed.Piop.Straddle.Defs.Executable
import BinaryJoltQed.Piop.Straddle.Defs.Records
import BinaryJoltQed.Piop.Straddle.Defs.Relation

/-!
# Statements about the Zicclsm port protocols

This file states, for each port protocol and each challenge phase around it, completeness,
round-by-round soundness and round-by-round knowledge soundness with ArkLib's definitions, and the
bound on the soundness errors along any execution (the protocol's ledger terms). It also states
the final check of each Sum-check member in terms of the openings and of the Rust formula, the
refinement of each protocol by a successful replay of its executable member, the projection of
the router's straddle wire onto the hosted link members, the interfaces between the phases, and
what the claims mean for the machine's straddling accesses. The statements are `Prop`s; their
proofs are in `Proofs/`.

Completeness holds with error zero for every challenge oracle. None of these protocols samples a
prime, so the error of the Rust sampler and that of the ideal sampler are both zero, and the
statement for every challenge oracle covers both.

## Main statements

* `StraddleLinkDrawComplete`, `StraddleLinkDrawRoundByRoundSound`,
  `StraddleLinkDrawKnowledgeSound`, `StraddleLinkDrawPathErrorLe`, `LinkDrawReplayRefines`:
  the link draws $(\alpha, u)$ and reported targets.
* `StraddleLinkComplete`, `StraddleLinkRoundByRoundSound`, `StraddleLinkKnowledgeSound`,
  `StraddleLinkPathErrorLe`, `StraddleLinkTerminalClaimIff`, `StraddleLinkFinalCheckMatchesRust`,
  `StraddleLinkReplayRefines`: the straddle link.
* `StraddleWireReconstructs` relates both parts of the wire to the configured cycle openings.
* `StraddleMembersProject`, `RecordLinksProject`: the hosted link members and each family's
  inputs to the record reduction.
* `LinkDrawFeedsLink`, `StraddleLinkIdentityAgrees`, `StraddleLinkGivesAgreement`: the link
  identity is the link's claim, and it makes every live record agree with its cycle.
* `ComparisonComplete`, `ComparisonRoundByRoundSound`, `ComparisonKnowledgeSound`,
  `ComparisonPathErrorLe`, `ComparisonReplayRefines`, `PortReadsMatchHistory`: the comparison draws
  $(\rho, \beta)$ and the equality of the records' old words with the RAM history.
* `ProtectionAddressIsDrawEqPoint`, `ProtectionAddressComplete`,
  `ProtectionAddressRoundByRoundSound`, `ProtectionAddressKnowledgeSound`,
  `ProtectionAddressPathErrorLe`, `ProtectionMaskMatchesExecutable`: the protection address draw.
* `ReadFoldDrawComplete`, `ReadFoldDrawRoundByRoundSound`, `ReadFoldDrawKnowledgeSound`,
  `ReadFoldDrawPathErrorLe`, `ProtectionPhasePathErrorLe`, `ProtectionPhaseReplayRefines`: the
  protection coefficient and the read folds, and the whole protection phase.
* `ProtectionZeroCheckVanishes`, `ProtectedPortIncrementKeeps`: the vanishing joint residual keeps
  every protected word unwritten.
* `ProtectionOutputFeedsFolds`, `ComparisonOutputFeedsFolds`, `PortAwareReadClaimDecomposes`:
  the read check's claim combines the native read, the comparisons and the protection residual.
* `PortAwareReadComplete`, `PortAwareReadRoundByRoundSound`, `PortAwareReadKnowledgeSound`,
  `PortAwareReadPathErrorLe`, `PortAwareReadTerminalClaimIff`,
  `PortAwareReadFinalCheckMatchesRust`, `PortAwareReadReplayRefines`,
  `PortAwareReadExtendsNative`: the port-aware read check.
* `LinkMemberProjects`, `ReadMemberProjects`, `ValueMemberProjects`: the shared witness gives
  the standalone claims at every round and preserves pending claims across output updates.
* `ReadOutputFeedsValue`, `InitialMemoryMatchesExecutable`: the reported RAM claims and
  the evaluation of public memory at the read point.
* `ValueCoefficientComplete`, `ValueCoefficientRoundByRoundSound`, `ValueCoefficientKnowledgeSound`,
  `ValueCoefficientPathErrorLe`, `ValueCoefficientReplayRefines`: the native RAM value fold.
* `PortAwareValueComplete`, `PortAwareValueRoundByRoundSound`, `PortAwareValueKnowledgeSound`,
  `PortAwareValuePathErrorLe`, `PortAwareValueTerminalClaimIff`,
  `PortAwareValueFinalCheckMatchesRust`, `PortAwareValueReplayRefines`,
  `PortAwareValueExtendsNative`: the port-aware value check.
* `ValueClaimIsHistory`, `HistoryAppliesAgreedRecord`: the value claim is the RAM history, and the
  history is the machine's RAM after each cycle.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Straddle

open scoped ENNReal NNReal
open CPoly CompPoly Interactive Interaction OracleComp PFunctor FreeM Sumcheck
open BinaryJoltQed.Bytecode BinaryJoltQed.Rv64i BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Stages
open BinaryJoltQed.Verifier.Sumcheck (CompressedRound NonceSchedule)
open BinaryJoltQed.Piop.Memory.Value (coefficientPairProtocolSpec)

/-! ## The link draws -/

/-- **Completeness of the link phase.** If every link identity holds, the honest targets
agree with both the cycles and the records for every challenge oracle. -/
def StraddleLinkDrawComplete : Prop :=
  ∀ (config : PortConfig)
    (oracle : StatefulOracle unifSpec
      (challengeSpec oracleRoles (linkDrawProtocolSpec config))),
    (Choreo.oracleReduction (straddleLinkDraw config)).completeness oracle
      (withoutWitness (linkDrawInputLanguage config))
      (withoutWitness (linkDrawOutputLanguage config)) 0

/-- **Round-by-round soundness of the link phase.** A false identity for any one family
suffices. The single node costs the largest $(m+1)/2^{128}$ over occupied families. -/
def StraddleLinkDrawRoundByRoundSound : Prop :=
  ∀ (config : PortConfig),
    (Choreo.oracleVerifier (straddleLinkDraw config)).rbrSoundness
      (linkDrawInputLanguage config) (linkDrawOutputLanguage config)
      (linkDrawRoundError config)

/-- **Round-by-round knowledge soundness of the link phase.** The same node error
applies with the committed data attached and empty prover states. -/
def StraddleLinkDrawKnowledgeSound : Prop :=
  ∀ (config : PortConfig),
    (Choreo.oracleVerifier (straddleLinkDraw config)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ linkDrawInputLanguage config)
      (fun _ _ output (_ : Unit) => output ∈ linkDrawOutputLanguage config)
      (linkDrawRoundError config)

/-- **The straddle contribution to the host's link phase.** The phase costs at most the
maximum of the other relations' loss and the largest straddle loss, divided by the field size.
`crates/binary-jolt-verifier/src/grinding/phase.rs::loss` -/
def StraddleLinkDrawPathErrorLe : Prop :=
  ∀ (config : PortConfig) (otherLoss : ℕ) (path : Path (linkDrawProtocolSpec config)),
    ∑ node ∈ challengeNodesOn oracleRoles (linkDrawProtocolSpec config) path,
        linkDrawRoundError config node
      ≤ (max otherLoss (linkLoss config) : ℕ) / (2 : ℝ≥0∞) ^ 128

/-- **The two sides of the link use the same reported target.** Given any targets, the record
checks and the cycle Sum-check inputs hold together exactly when the drawn identities hold and
the targets agree with the records. A wrong target cannot disappear between the checks.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::member_target` -/
def LinkDrawFeedsLink : Prop :=
  ∀ (config : PortConfig) (claims : LinkInput config) (data : config.Oracle.Data),
    (claims, data) ∈ linkDrawOutputLanguage config ↔
      claims.RecordTargets data ∧ ∀ port : config.Port,
        let draws := claims.links port
        LinkIdentityAt (config.plan.family port) (config.cycles data)
          ((config.trace data).records port) (LinkCoefficients.ofVector draws.1)
          claims.bitPoint draws.2

/-- **Each occupied family retains its own link claim for the record reduction.** Looking up
a family recovers its reported target, its three coefficients and its record point, even when
the two families have different widths. With both families present, the load and store lookups
must both succeed. This projection does not assume that the targets are correct.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs::StraddleReads::bind` -/
def RecordLinksProject : Prop :=
  ∀ (config : PortConfig) (input : LinkInput config),
    (∀ port : config.Port,
      input.recordLink (config.plan.family port) =
        some ⟨LinkCoefficients.ofVector (input.links port).1, (input.links port).2,
          input.targets port⟩) ∧
    (∀ family, input.recordLink family = none ↔ ∀ port, config.plan.family port ≠ family) ∧
    (config.plan = .both → (input.recordLink .load).isSome ∧ (input.recordLink .store).isSome)

/-- **The link projection preserves every partial claim.** The first comparison still requires
all reported targets and openings, as well as the quiet cycles, native read, protection and
undrawn comparison identities. These obligations apply to arbitrary router outputs. -/
def LinkMemberProjects : Prop :=
  ∀ (config : PortConfig) (claims : RouterClaims config) (data : config.Oracle.Data),
    let input := claims.toLinkInput
    (∀ (port : config.Port) (remaining : ℕ) (fixed : FixedPoint config.logT remaining)
        (claimedSum : F128),
      (((claimedSum, fixed), data) ∈ (input.linkMember port).language ![0, 1] remaining ↔
        ((claimedSum, fixed), input.columns data port) ∈
          (linkSummand config.logT (config.plan.family port)
            (LinkCoefficients.ofVector (input.links port).1)).language ![0, 1] remaining)) ∧
    ((claims.startComparisons, data) ∈ comparisonLanguage config 0 ↔
      input.RecordTargets data ∧ (config.trace data).PortCyclesQuiet ∧
      claims.NativeAndProtection data ∧
      ∀ port, ((claims.cycle, claims.openings port), input.columns data port) ∈
        linkOutputLanguage config.logT (config.plan.family port) ∧
        ∀ draw, (claims.comparisonAt data port).HoldsAt draw)

/-- **The link replay returns the vector and reported targets in plan order.** Each family's
coefficients precede its point. The protocol retains the bit point, targets and witness.
The executable helper absorbs the targets before batching. `runReplay` erases those events.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleDraws::draw_groups`,
`crates/binary-jolt-verifier/src/stages/hosted.rs::reduce` -/
def LinkDrawReplayRefines : Prop :=
  ∀ (config : PortConfig) (bitPoint : Fin 6 → F128) (data : config.Oracle.Data)
    (targets : config.Port → F128) (drawn : List F128) (claims : LinkInput config)
    (unused : List F128),
    (linkDrawReplay config bitPoint targets).runReplay drawn = .ok (claims, unused) →
    let evaluation := (straddleLinkDraw config bitPoint).eval data ⟨claims.links, targets, ⟨⟩⟩
    drawn = (List.finRange config.plan.readers).flatMap (fun port =>
      List.ofFn (claims.links port).1 ++ List.ofFn (claims.links port).2) ++ unused ∧
      claims.bitPoint = bitPoint ∧ claims.targets = targets ∧
      (∀ check ∈ evaluation.1, check.holds = true) ∧ evaluation.2 = (claims, data)

/-! ## The straddle link -/

/-- **Completeness of the straddle link.** For every challenge oracle, an honest prover whose
link columns sum to the claimed link value makes the verifier accept with probability one, and
its openings are the columns' values at the final point. -/
def StraddleLinkComplete : Prop :=
  ∀ (logT : ℕ) (family : Family) (α : LinkCoefficients)
    (oracle : StatefulOracle unifSpec
      (challengeSpec oracleRoles (straddleLinkProtocolSpec logT family))),
    (Choreo.oracleReduction (straddleLink logT family α)).completeness oracle
      (withoutWitness ((linkSummand logT family α).language ![0, 1] logT))
      (withoutWitness (linkOutputLanguage logT family)) 0

/-- **Round-by-round soundness of the straddle link**, from the claims that the link summand
sums to the claimed value to `linkOutputLanguage`, with uniform challenges and the error
`straddleLinkRoundError`: $2/2^{128}$ for each of the $t$ round challenges. -/
def StraddleLinkRoundByRoundSound : Prop :=
  ∀ (logT : ℕ) (family : Family) (α : LinkCoefficients),
    (Choreo.oracleVerifier (straddleLink logT family α)).rbrSoundness
      ((linkSummand logT family α).language ![0, 1] logT) (linkOutputLanguage logT family)
      (straddleLinkRoundError logT family)

/-- **Round-by-round knowledge soundness of the straddle link**, with the same languages, empty
witnesses and the error `straddleLinkRoundError`. -/
def StraddleLinkKnowledgeSound : Prop :=
  ∀ (logT : ℕ) (family : Family) (α : LinkCoefficients),
    (Choreo.oracleVerifier (straddleLink logT family α)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ (linkSummand logT family α).language ![0, 1] logT)
      (fun _ _ output (_ : Unit) => output ∈ linkOutputLanguage logT family)
      (straddleLinkRoundError logT family)

/-- **The straddle link's ledger term.** Along any execution the errors of
`straddleLinkRoundError` sum to at most $2t/2^{128}$. -/
def StraddleLinkPathErrorLe : Prop :=
  ∀ (logT : ℕ) (family : Family) (path : Path (straddleLinkProtocolSpec logT family)),
    ∑ node ∈ challengeNodesOn oracleRoles (straddleLinkProtocolSpec logT family) path,
        straddleLinkRoundError logT family node
      ≤ 2 * (logT : ℝ≥0∞) / (2 : ℝ≥0∞) ^ 128

/-- With every cycle coordinate fixed, the link summand's claim holds exactly when the claimed
sum is the verifier's final formula `linkTerminal` in the true values, a store reading the
increment as zero. -/
def StraddleLinkTerminalClaimIff : Prop :=
  ∀ (logT : ℕ) (family : Family) (α : LinkCoefficients) (claimedSum : F128)
    (point : FixedPoint logT 0) (tables : LinkColumn → Fin (2 ^ logT) → F128),
    ((claimedSum, point), tables) ∈ (linkSummand logT family α).language ![0, 1] 0 ↔
      linkTerminal family α (linkWireAt family point tables).memberOpenings = claimedSum

/-- **The straddle link's final check is the Rust link evaluation.** On every transcript of
Sum-check rounds followed by the wire values, the verifier of `straddleLink` passes every check
exactly when the rounds pass theirs and the final claim equals the Rust evaluation `evaluate_link`
of the family's link terms (`linkTerms`, `evaluateLink`) at the family's member openings, and it
outputs the final point with the wire values.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::members` -/
def StraddleLinkFinalCheckMatchesRust : Prop :=
  ∀ (logT : ℕ) (family : Family) (α : LinkCoefficients)
    (statement : F128 × (linkSummand logT family α).Stmt logT)
    (tables : LinkColumn → Fin (2 ^ logT) → F128)
    (rounds : OracleTranscript (quadraticCodec.sumcheckProtocolSpec logT))
    (wire : LinkWire family),
    let roundEvaluation := ((linkSummand logT family α).sumcheckWith ![0, 1] quadraticCodec logT
      Unit statement).eval tables rounds
    let evaluation := (straddleLink logT family α statement).eval tables
      (Generic.Transcript.append (quadraticCodec.sumcheckProtocolSpec logT)
        (fun _ => openingsProtocolSpec (LinkWire family)) rounds ⟨wire, ⟨⟩⟩)
    ((∀ check ∈ evaluation.1, check.holds = true) ↔
      (∀ check ∈ roundEvaluation.1, check.holds = true) ∧
        roundEvaluation.2.1.1 = evaluateLink (linkTerms family α) wire.weight
          wire.memberOpenings.source) ∧
    evaluation.2 = ((roundEvaluation.2.1.2, wire), roundEvaluation.2.2)

/-- **A successful replay of the link member refines the straddle link.** If replaying
`straddleLinkReplay` (the executable Sum-check rounds `Verifier.Sumcheck.rounds` and the Rust link
evaluation) on the challenge list `drawn` accepts with round challenges `point` and leftover
challenges `unused`, then the verifier of `straddleLink`, on the same compressed messages and
challenges (`compressedRoundTranscript`) and the same wire values, passes every check, outputs the
point and the wire values, and leaves the attached columns unchanged. Rust runs this member inside
the cycle router; `Verifier/` has no such stage yet. -/
def StraddleLinkReplayRefines : Prop :=
  ∀ (logT : ℕ) (family : Family) (α : LinkCoefficients) (claim : F128)
    (messages : Vector (CompressedRound 2) logT) (nonces : NonceSchedule logT 2)
    (wire : LinkWire family) (tables : LinkColumn → Fin (2 ^ logT) → F128)
    (drawn : List F128) (point : Vector F128 logT) (unused : List F128),
    (straddleLinkReplay logT family α claim messages nonces wire).runReplay drawn =
      .ok (point, unused) →
    let evaluation := (straddleLink logT family α (claim, FixedPoint.initial logT)).eval tables
      (Generic.Transcript.append (quadraticCodec.sumcheckProtocolSpec logT)
        (fun _ => openingsProtocolSpec (LinkWire family))
        (compressedRoundTranscript logT (fun index => messages[index]) (fun index => point[index]))
        ⟨wire, ⟨⟩⟩)
    (∀ check ∈ evaluation.1, check.holds = true) ∧
      evaluation.2 = ((⟨point.toList, by simp⟩, wire), tables)

open BinaryJoltQed.Piop.Integer.Bridge (CycleValues StraddleOpening straddleFamilies)

/-- Pair the targets sent before the rounds with the native counts and the late weights.
The store occupies the second position exactly when a load precedes it.
`crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleOutputs::read_straddle` -/
def StraddleWire.ofConfigured {advice load store : Bool}
    (values : CycleValues advice load store) (opening : StraddleOpening load store)
    (targets : Fin (straddleFamilies load store).length → F128) : StraddleWire where
  cells := if h : (load || store) = true then some (opening.cells h) else none
  families
    | .load => if h : load = true then
        let i : Fin (straddleFamilies load store).length :=
          ⟨0, by cases store <;> simp [straddleFamilies, h]⟩
        some ⟨values.loadCount h, targets i, opening.weights i⟩
      else none
    | .store => if h : store = true then
        let i : Fin (straddleFamilies load store).length :=
          ⟨load.toNat, by cases load <;> simp [straddleFamilies, h]⟩
        some ⟨values.storeCount h, targets i, opening.weights i⟩
      else none

/-- **The standalone wire reconstructs the configured cycle outputs.** Variant ends with the
occupied counts. Memory reports the increment once for a load. The port and gather fields
separate the native openings from the shared cells and weights.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch`,
`crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleInputs::read_native`,
`crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleOutputs::read_straddle` -/
def StraddleWireReconstructs : Prop :=
  ∀ (advice load store : Bool) (values : CycleValues advice load store)
    (opening : StraddleOpening load store) (targets : Fin (straddleFamilies load store).length → F128)
    (ports gather : List F128),
    let wire := StraddleWire.ofConfigured values opening targets
    let base := values.base.toList
    straddleWireValues wire = opening.wireOutputs ∧
      base.take 10 ++ (if h : advice = true then [values.advice h] else []) ++
        straddleWireCounts wire ++ (base.drop 10).take 5 ++
        (if h : load = true then [values.increment h] else []) ++ base.drop 15 ++
        ports ++ gather ++ straddleWireValues wire =
      values.expanded ++ ports ++ gather ++ opening.wireOutputs

/-- **The router projects the occupied links in load-first order.** Each member starts from
its target sent before the rounds and checks `linkTerminal` on its projected openings.
The late message contains only the shared cells and weights. The hosted load also requires
and reuses the native increment. A store uses zero. At any cycle point, `linkOutputLanguage`
requires exactly the column values for the shared cells, weight, old destination and, for
a load, increment.
`crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleInputs::read`,
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::members` -/
def StraddleMembersProject : Prop :=
  ∀ (wire : StraddleWire) (links : Family → Option LinkCoefficients) (inc : Option F128)
    (rdPre : F128) (members : List HostedLinkMember),
    straddleMembers wire links inc rdPre = some members →
    members.map HostedLinkMember.family =
        [Family.load, Family.store].filter (fun family => (wire.families family).isSome) ∧
      members.map HostedLinkMember.input =
        [Family.load, Family.store].filterMap (fun family =>
          (wire.families family).map StraddleFamilyWire.link) ∧
      members.flatMap HostedLinkMember.outputs = hostedLinkOutputs wire inc ∧
      ((wire.families .load).isSome → inc.isSome) ∧
      ∀ member ∈ members, ∃ (cells : RouterCells) (values : StraddleFamilyWire)
        (α : LinkCoefficients) (projected : LinkWire member.family),
        wire.cells = some cells ∧ wire.families member.family = some values ∧
          links member.family = some α ∧ member.input = values.link ∧
          projected.cells = cells ∧ projected.weight = values.weight ∧ projected.rdPre = rdPre ∧
          (∀ hLoad, inc = some (projected.inc hLoad)) ∧
          member.terminal = linkTerminal member.family α projected.memberOpenings ∧
          ∀ (logT : ℕ) (point : FixedPoint logT 0) (tables : LinkColumn → Fin (2 ^ logT) → F128),
            let value := fun column => tableValue (tables column) point.point
            ((point, projected), tables) ∈ linkOutputLanguage logT member.family ↔
              cells.code = value .code ∧ cells.address = value .address ∧
              values.weight = value .weight ∧ rdPre = value .rdPre ∧
              (member.family = .load → inc = some (value .inc))

/-- **The link identity makes every live record agree with its cycle.** Let every live record of
a family have a kind of that family. If the link identity holds for every choice of the link
coefficients, the bit point and the record point, then every live record points at a cycle of the
trace, and that cycle carries the record's kind code, the address $8A+o$, and the record's value
word: for a load, $\mathrm{RdPre}\oplus\mathrm{Inc}$ is the load result, and for a store,
$\mathrm{RdPre}$ is the source.

The three draws make the identity hold for every choice up to the Schwartz–Zippel error of
$(\alpha, b, u)$, which the composition charges.
`docs/book/src/04-families.md` -/
def StraddleLinkIdentityAgrees : Prop :=
  ∀ (logT recordBits : ℕ) (family : Family) (cycles : Fin (2 ^ logT) → LinkCycle)
    (records : Fin (2 ^ recordBits) → Option StraddleRecord),
    (∀ index record, records index = some record → record.kind ∈ family.kinds) →
    LinkIdentity family cycles records →
    ∀ index record, records index = some record →
      ∃ hCycle : record.cycle < 2 ^ logT, LinkAgrees family (cycles ⟨record.cycle, hCycle⟩) record

/-- **Link agreement with a decoded row gives the record's kind, address and value.** If a
record of a family agrees in the link with the words of a decoded row (`linkCycleOf`), then the
row's access kind is the record's kind, its RAM word and byte offset are the record's, and the
record's source (a store) or result (a load) is the row's. The bounds on the word indices make
the 64-bit address $8A+o$ determine $A$.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::members` -/
def StraddleLinkGivesAgreement : Prop :=
  ∀ (config : Configuration) (family : Family) (row : BytecodeRow) (base : BaseWords)
    (parts : SourceParts) (record : StraddleRecord),
    record.kind ∈ family.kinds →
    parts.ramIndex.toNat < 2 ^ 61 →
    record.baseWord < 2 ^ 61 →
    LinkAgrees family (linkCycleOf config row base parts) record →
    LinkAgreement config row base parts record

/-! ## The comparisons -/

/-- **Completeness of one comparison.** The honest target agrees with the records and
the history for every draw. Earlier reports and later identities remain unchanged. -/
def ComparisonComplete : Prop :=
  ∀ (config : PortConfig) (port : config.Port)
    (oracle : StatefulOracle unifSpec
      (challengeSpec oracleRoles (comparisonProtocolSpec (config.width port)))),
    (Choreo.oracleReduction (comparison config port)).completeness oracle
      (withoutWitness (comparisonLanguage config port.val))
      (withoutWitness (comparisonLanguage config (port.val + 1))) 0

/-- **Round-by-round soundness of one comparison.** The joint degree in $\rho$ and $\beta$
is at most $m+2$. The target must agree with both sides after the draw. -/
def ComparisonRoundByRoundSound : Prop :=
  ∀ (config : PortConfig) (port : config.Port),
    (Choreo.oracleVerifier (comparison config port)).rbrSoundness
      (comparisonLanguage config port.val) (comparisonLanguage config (port.val + 1))
      (comparisonRoundError (config.width port))

/-- **Round-by-round knowledge soundness of one comparison.** The same node error
applies with the committed data attached and empty prover states. -/
def ComparisonKnowledgeSound : Prop :=
  ∀ (config : PortConfig) (port : config.Port),
    (Choreo.oracleVerifier (comparison config port)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ comparisonLanguage config port.val)
      (fun _ _ output (_ : Unit) => output ∈ comparisonLanguage config (port.val + 1))
      (comparisonRoundError (config.width port))

/-- **A comparison's ledger term.** Along any execution the errors sum to at most
$(m+2)/2^{128}$, the loss of the comparison phase's relation in `grinding/phase.rs::loss`. -/
def ComparisonPathErrorLe : Prop :=
  ∀ (recordBits : ℕ) (path : Path (comparisonProtocolSpec recordBits)),
    ∑ node ∈ challengeNodesOn oracleRoles (comparisonProtocolSpec recordBits) path,
        comparisonRoundError recordBits node
      ≤ ((recordBits : ℝ≥0∞) + 2) / (2 : ℝ≥0∞) ^ 128

/-- **The comparison replay preserves earlier reports and appends the supplied target.**
The verifier consumes the lane and record coordinates, then the coefficient. The executable
helper absorbs the target before the next draw. `runReplay` erases absorption events, so this
refinement leaves their transcript order unchecked.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::draw_comparisons` at `9780f8d31a` -/
def ComparisonReplayRefines : Prop :=
  ∀ (config : PortConfig) (port : config.Port) (previous : ComparisonPrefix config port.val)
    (data : config.Oracle.Data) (target : F128) (drawn : List F128)
    (vector : ComparisonVector (config.width port)) (reported : F128) (unused : List F128),
    (comparisonReplay (config.width port) target).runReplay drawn = .ok ((vector, reported), unused) →
    let evaluation := (comparison config port previous).eval data
      (Generic.Transcript.append (challengeProtocolSpec (ComparisonVector (config.width port)))
        (fun _ => openingsProtocolSpec F128) ⟨vector, ⟨⟩⟩ ⟨reported, ⟨⟩⟩)
    drawn = List.ofFn vector.1 ++ vector.2 :: unused ∧ reported = target ∧
      (∀ check ∈ evaluation.1, check.holds = true) ∧
      evaluation.2 = (ComparisonPrefix.append port previous vector target, data) ∧
      evaluation.2.1.reports port (Nat.lt_succ_self port.val) = (⟨vector.1, vector.2⟩, target) ∧
      ∀ (earlier : config.Port) (hEarlier : earlier.val < port.val),
        evaluation.2.1.reports earlier (Nat.lt_succ_of_lt hEarlier) = previous.reports earlier hEarlier

/-- **The comparison identity makes each record's old words the RAM history.** Let every live
record name a cycle of the trace and two words inside RAM. If for every bit point $b$ and every
comparison draw $(\rho, \beta)$ the read side
$\sum_{k,j}\mathrm{RA}_P[k,j]\,\mathrm{lift}_b(M_j[k])$ equals the target
$\sum_{g,\ell}\beta\,\mathrm{eq}(\rho,(\ell,g))\,\mathrm{lift}_b(M_\ell(g))$ from the records'
committed old words, then each record's old words are RAM words $A$ and $A+1$ of the history
before its cycle: lane $0$ gives $M_0$ and lane $1$ gives $M_1$. These are
`StraddleRecord.Agrees.oldLow` and `oldHigh` when the history is the machine's RAM.
`PortAwareReadClaimDecomposes` and the read fold draw separate each family's comparison from the
read check's combined claim.
`docs/arklib-model/mask3-ports.md`, item 4 -/
def PortReadsMatchHistory : Prop :=
  ∀ (shape : ReadShape) (recordBits : ℕ)
    (history : ℕ → Fin (2 ^ shape.addressBits) → BitVec 64)
    (records : Fin (2 ^ recordBits) → Option StraddleRecord),
    (∀ index record, records index = some record →
      record.baseWord + 1 < 2 ^ shape.addressBits ∧ record.cycle < 2 ^ shape.cycleBits) →
    (∀ (b : Fin 6 → F128) (draw : ComparisonDraw recordBits),
      (⟨history, records, b⟩ : ComparisonStatement shape recordBits).HoldsAt draw) →
    ∀ index record, records index = some record →
      ∀ hInside : record.baseWord + 1 < 2 ^ shape.addressBits,
        record.oldLow = history record.cycle ⟨record.baseWord, by omega⟩ ∧
          record.oldHigh = history record.cycle ⟨record.baseWord + 1, hInside⟩

/-! ## The protection address draw -/

/-- The protection address draw is ArkLib's equality-point draw for the protection residual. -/
def ProtectionAddressIsDrawEqPoint : Prop :=
  ∀ (logK : ℕ) (protectedWords : List (ℕ × ℕ)),
    protectionAddress logK protectedWords =
      (protectionSummand logK protectedWords).drawEqPoint logK Unit

/-- **Completeness of the protection address draw.** For every challenge oracle, if the
protection residual vanishes on the cube, then the weighted claim with sum zero holds at every
address point. -/
def ProtectionAddressComplete : Prop :=
  ∀ (logK : ℕ) (protectedWords : List (ℕ × ℕ))
    (oracle : StatefulOracle unifSpec
      (challengeSpec oracleRoles (protectionAddressProtocolSpec logK))),
    (Choreo.oracleReduction (protectionAddress logK protectedWords)).completeness oracle
      (withoutWitness ((protectionSummand logK protectedWords).zeroCheckLanguage logK))
      (withoutWitness ((protectionSummand logK protectedWords).eqWeighted.language ![0, 1] logK))
      0

/-- **Round-by-round soundness of the protection address draw**, from the zero-check that the
residual vanishes on the cube to the weighted claim at $q$, with the error $a/2^{128}$. -/
def ProtectionAddressRoundByRoundSound : Prop :=
  ∀ (logK : ℕ) (protectedWords : List (ℕ × ℕ)),
    (Choreo.oracleVerifier (protectionAddress logK protectedWords)).rbrSoundness
      ((protectionSummand logK protectedWords).zeroCheckLanguage logK)
      ((protectionSummand logK protectedWords).eqWeighted.language ![0, 1] logK)
      (protectionAddressRoundError logK)

/-- **Round-by-round knowledge soundness of the protection address draw**, with the same
languages, empty witnesses and the error $a/2^{128}$. -/
def ProtectionAddressKnowledgeSound : Prop :=
  ∀ (logK : ℕ) (protectedWords : List (ℕ × ℕ)),
    (Choreo.oracleVerifier (protectionAddress logK protectedWords)).rbrKnowledgeSoundness
      (fun input (_ : Unit) =>
        input ∈ (protectionSummand logK protectedWords).zeroCheckLanguage logK)
      (fun _ _ output (_ : Unit) =>
        output ∈ (protectionSummand logK protectedWords).eqWeighted.language ![0, 1] logK)
      (protectionAddressRoundError logK)

/-- **The protection address draw's ledger term.** Along any execution the errors sum to at most
$a/2^{128}$. This bound is for the address alone. The ledger uses the joint phase bound
`ProtectionPhasePathErrorLe`. -/
def ProtectionAddressPathErrorLe : Prop :=
  ∀ (logK : ℕ) (path : Path (protectionAddressProtocolSpec logK)),
    ∑ node ∈ challengeNodesOn oracleRoles (protectionAddressProtocolSpec logK) path,
        protectionAddressRoundError logK node
      ≤ (logK : ℝ≥0∞) / (2 : ℝ≥0∞) ^ 128

/-- **The protection mask is the executable mask.** The multilinear extension of the
protected-word mask at an address point equals the executable verifier's succinct evaluation
`Exec.protectionMask`, which `Verifier.Stages.Memory.Read.run` uses for the protection weight. -/
def ProtectionMaskMatchesExecutable : Prop :=
  ∀ (logK : ℕ) (protectedWords : List (ℕ × ℕ)) (point : Fin logK → F128),
    tableValue (maskTable logK protectedWords) point =
      Exec.protectionMask (Array.ofFn point) protectedWords

/-- **The zero-check of the joint protection residual keeps every protected word unwritten.**
Let every cycle that a live record names have a native access that stores nothing or has a zero
increment (`PortTrace.PortCyclesQuiet`). If for every bit point $b$ and cycle point $r_3$ the
joint residual $N(b,r_3)+C(k)\,\mathrm{WA}_{b,r_3}(k)$ of the execution vanishes at every address,
then at every protected word and every cycle both the port increment and the native write are
zero. At a Boolean cycle $j$ the two parts separate: $\mathrm{WA}$ is zero off the store records'
cycles, and $N$ is zero on them by the hypothesis. The residual is a polynomial identity in $b$
and $r_3$, drawn before $q$ (`docs/arklib-model/mask3-ports.md`, item 5).
`docs/book/src/07-soundness.md` -/
def ProtectionZeroCheckVanishes : Prop :=
  ∀ {plan : Occupancy} {logK logT : ℕ} {recordBits : Family → ℕ}
    (trace : PortTrace plan logK logT recordBits)
    (protectedWords : List (ℕ × ℕ)),
    trace.PortCyclesQuiet →
    (∀ (b : Fin 6 → F128) (r₃ : Fin logT → F128),
      (FixedPoint.initial logK, protectionColumnsOf trace protectedWords b r₃) ∈
        (protectionSummand logK protectedWords).zeroCheckLanguage logK) →
    ∀ (word : Fin (2 ^ logK)) (cycle : Fin (2 ^ logT)), ProtectedWord protectedWords word →
      portIncrement trace.storeRecords cycle.val word.val = 0 ∧
        nativeWrite trace.accesses cycle.val word = 0

/-- **A zero protected port increment keeps both words of a split store protected.** At a cycle
whose records are odd in number and agree on their first word and increments, as records agreeing
with the cycle do (`StraddleRecord.Agrees`), a zero combined port increment at every protected
word gives `StraddleRecord.KeepsProtected` for each record: each of its two increments vanishes if
its word is protected. -/
def ProtectedPortIncrementKeeps : Prop :=
  ∀ (logK : ℕ) (protectedWords : List (ℕ × ℕ)) (records : List StraddleRecord) (cycle : ℕ),
    (∀ word : Fin (2 ^ logK), ProtectedWord protectedWords word →
      portIncrement records cycle word.val = 0) →
    (StraddleRecord.recordsAt records cycle).length % 2 = 1 →
    (∀ first ∈ StraddleRecord.recordsAt records cycle,
      ∀ second ∈ StraddleRecord.recordsAt records cycle,
        first.baseWord = second.baseWord ∧ first.increment = second.increment) →
    ∀ record ∈ StraddleRecord.recordsAt records cycle,
      StraddleRecord.KeepsProtected (memorySize := 2 ^ logK)
        (ProtectedWord (n := logK) protectedWords) record

/-! ## The protection coefficient and the read folds -/

/-- **Completeness of the protection phase.** If the residual vanishes everywhere and
each read claim holds, every draw gives a true read input with all record claims intact. -/
def ReadFoldDrawComplete : Prop :=
  ∀ (config : PortConfig)
    (oracle : StatefulOracle unifSpec
      (challengeSpec oracleRoles (protectionPhaseProtocolSpec config.plan config.logK))),
    (Choreo.oracleReduction (readFoldDraw config)).completeness oracle
      (withoutWitness (readFoldInputLanguage config))
      (withoutWitness (readFoldOutputLanguage config)) 0

/-- **Round-by-round soundness of the protection phase.** The joint draw costs
$(a+2)/2^{128}$ with a writer and $1/2^{128}$ without one. A false record claim remains false
for every draw. -/
def ReadFoldDrawRoundByRoundSound : Prop :=
  ∀ (config : PortConfig),
    (Choreo.oracleVerifier (readFoldDraw config)).rbrSoundness
      (readFoldInputLanguage config) (readFoldOutputLanguage config)
      (protectionPhaseRoundError config.plan config.logK)

/-- **Round-by-round knowledge soundness of the protection phase.** The same node error
applies with the committed data attached and empty prover states. -/
def ReadFoldDrawKnowledgeSound : Prop :=
  ∀ (config : PortConfig),
    (Choreo.oracleVerifier (readFoldDraw config)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ readFoldInputLanguage config)
      (fun _ _ output (_ : Unit) => output ∈ readFoldOutputLanguage config)
      (protectionPhaseRoundError config.plan config.logK)

/-- **The reader-only ledger term.** The native coefficient and the read fold enter linearly.
There is no address draw and only one challenge node. -/
def ReadFoldDrawPathErrorLe : Prop :=
  ∀ (logK : ℕ) (path : Path (protectionPhaseProtocolSpec .loadOnly logK)),
    ∑ node ∈ challengeNodesOn oracleRoles (protectionPhaseProtocolSpec .loadOnly logK) path,
        protectionPhaseRoundError .loadOnly logK node
      ≤ 1 / (2 : ℝ≥0∞) ^ 128

/-- **The protection phase's ledger term with a writer.** The degree bound includes the
address coordinates, the coefficient and the read folds in one node.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::groups` -/
def ProtectionPhasePathErrorLe : Prop :=
  ∀ (plan : Occupancy) (logK : ℕ) (path : Path (protectionPhaseProtocolSpec plan logK)),
    plan.writers = 1 →
    ∑ node ∈ challengeNodesOn oracleRoles (protectionPhaseProtocolSpec plan logK) path,
        protectionPhaseRoundError plan logK node
      ≤ ((logK : ℝ≥0∞) + 2) / (2 : ℝ≥0∞) ^ 128

-- NOTE: Rust absorbs the protection tag and checks a nonce when the phase requires grinding.
-- Both belong to the Fiat–Shamir layer.
/-- **The protection replay refines the joint challenge.** The replay consumes the address
coordinates only for an occupied writer, then the protection coefficient and each read fold.
The verifier retains all earlier reports and the same witness.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw` -/
def ProtectionPhaseReplayRefines : Prop :=
  ∀ (config : PortConfig) (claims : Comparisons config) (data : config.Oracle.Data)
    (drawn : List F128) (vector : ProtectionVector config.plan config.logK) (unused : List F128),
    (protectionPhaseReplay config.plan config.logK).runReplay drawn = .ok (vector, unused) →
    let evaluation := (readFoldDraw config claims).eval data ⟨vector, ⟨⟩⟩
    drawn = List.ofFn vector.1 ++ vector.2.1 :: List.ofFn vector.2.2 ++ unused ∧
      (∀ check ∈ evaluation.1, check.holds = true) ∧ evaluation.2 = (⟨claims, vector⟩, data)

/-! ## The read check's components -/

/-- **The weighted protection claim holds exactly when the protection component is zero.**
The address coordinates are the point $q$ for an occupied writer. With only loads the residual
is constant in the address, and the empty draw selects zero in the same identity. -/
def ProtectionOutputFeedsFolds : Prop :=
  ∀ {plan : Occupancy} {logK logT : ℕ} {recordBits : Family → ℕ}
    (trace : PortTrace plan logK logT recordBits) (protectedWords : List (ℕ × ℕ))
    (comparisons : (port : Fin plan.readers) → ComparisonDraw (recordBits (plan.family port)))
    (b : Fin 6 → F128) (r₃ : Fin logT → F128) (ramRead : F128) (targets : Fin plan.readers → F128)
    (coordinates : Fin (plan.addressBits logK) → F128),
    let address := plan.protectionPoint logK coordinates
    (((0 : F128), (FixedPoint.initial logK, (1 : F128), address)),
        protectionColumnsOf trace protectedWords b r₃) ∈
      (protectionSummand logK protectedWords).eqWeighted.language ![0, 1] logK ↔
    (readComponentsOf trace protectedWords comparisons b r₃ ramRead targets address).protection = 0

/-- **A comparison leaves two claims about the target that the prover sent.** The read side equals
the target exactly when the port discrepancy vanishes. The record side must still equal that
same target, even when the discrepancy is zero.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::draw_comparisons` at `9780f8d31a` -/
def ComparisonOutputFeedsFolds : Prop :=
  ∀ {plan : Occupancy} {logK logT : ℕ} {recordBits : Family → ℕ}
    (trace : PortTrace plan logK logT recordBits) (protectedWords : List (ℕ × ℕ))
    (comparisons : (port : Fin plan.readers) → ComparisonDraw (recordBits (plan.family port)))
    (b : Fin 6 → F128) (r₃ : Fin logT → F128) (ramRead : F128) (targets : Fin plan.readers → F128)
    (coordinates : Fin (plan.addressBits logK) → F128) (port : Fin plan.readers),
    let address := plan.protectionPoint logK coordinates
    let statement : ComparisonStatement (straddleShape plan logK logT) (recordBits (plan.family port)) :=
      ⟨trace.history, trace.records port, b⟩
    let recordClaim := targets port = portReadTarget (trace.records port) (comparisons port) b
    (recordClaim ∧ statement.readSide (comparisons port) = targets port) ↔
      (recordClaim ∧
        (readComponentsOf trace protectedWords comparisons b r₃ ramRead targets address).ports port = 0)

/-- **The read check's claim combines its components.** Let every cycle that a live record names
have a native access that stores nothing or has a zero increment. On the read columns of the
execution (`readColumnsOf`) at the comparisons' draws and the protection draws, the read summand
sums to $\mathrm{RamRead}(b,r_3)+\sum_c\gamma_c z_c$ exactly when the native read discrepancy, the
weighted joint protection residual and the port read discrepancies combine to zero:
$\delta_N+\gamma\,\delta_C+\sum_c\gamma_c\,\delta_c=0$. The hypothesis removes the cross term
$\gamma\,\mathrm{RA}_P\,C\,\mathrm{Store}\,\mathrm{Inc}$, and $\sum_k\mathrm{eq}(q,k)=1$ carries
the native residual $N$ into $\delta_C$.
`docs/book/src/07-soundness.md` -/
def PortAwareReadClaimDecomposes : Prop :=
  ∀ {plan : Occupancy} {logK logT : ℕ} {recordBits : Family → ℕ}
    (trace : PortTrace plan logK logT recordBits) (protectedWords : List (ℕ × ℕ))
    (comparisons : (port : Fin plan.readers) → ComparisonDraw (recordBits (plan.family port)))
    (vector : ProtectionVector plan logK) (b : Fin 6 → F128) (r₃ : Fin logT → F128)
    (ramRead : F128) (targets : Fin plan.readers → F128),
    trace.PortCyclesQuiet →
    let shape := straddleShape plan logK logT
    let draws := ProtectionVector.draws (plan := plan) (logK := logK) vector
    ((((ramRead + ∑ port, draws.folds port * targets port), FixedPoint.initial (logK + logT)),
        readColumnsOf trace protectedWords comparisons draws b) ∈
      (readSummand shape protectedWords (ReadChallenges.ofDraws shape r₃ draws)).language
        ![0, 1] (logK + logT) ↔
      (readComponentsOf trace protectedWords comparisons b r₃ ramRead targets
        draws.address).CombineToZero draws.coefficient draws.folds)

/-! ## The port-aware read check -/

/-- **Completeness of the port-aware read check.** For every challenge oracle, an honest prover
whose read columns sum to the claimed value makes the verifier accept with probability one, and
its openings are the columns' values at the final point. -/
def PortAwareReadComplete : Prop :=
  ∀ (shape : ReadShape) (protectedWords : List (ℕ × ℕ)) (challenges : ReadChallenges shape)
    (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (portAwareReadProtocolSpec shape))),
    (Choreo.oracleReduction (portAwareRead shape protectedWords challenges)).completeness oracle
      (withoutWitness ((readSummand shape protectedWords challenges).language ![0, 1]
        (shape.addressBits + shape.cycleBits)))
      (withoutWitness (readOutputLanguage shape)) 0

/-- **Round-by-round soundness of the port-aware read check**, from the claims that the read
summand sums to the claimed value to `readOutputLanguage`, with uniform challenges and the error
`portAwareReadRoundError`: $3/2^{128}$ for each of the $a+t$ round challenges. -/
def PortAwareReadRoundByRoundSound : Prop :=
  ∀ (shape : ReadShape) (protectedWords : List (ℕ × ℕ)) (challenges : ReadChallenges shape),
    (Choreo.oracleVerifier (portAwareRead shape protectedWords challenges)).rbrSoundness
      ((readSummand shape protectedWords challenges).language ![0, 1]
        (shape.addressBits + shape.cycleBits))
      (readOutputLanguage shape)
      (portAwareReadRoundError shape)

/-- **Round-by-round knowledge soundness of the port-aware read check**, with the same
languages, empty witnesses and the error `portAwareReadRoundError`. -/
def PortAwareReadKnowledgeSound : Prop :=
  ∀ (shape : ReadShape) (protectedWords : List (ℕ × ℕ)) (challenges : ReadChallenges shape),
    (Choreo.oracleVerifier (portAwareRead shape protectedWords challenges)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ (readSummand shape protectedWords challenges).language
        ![0, 1] (shape.addressBits + shape.cycleBits))
      (fun _ _ output (_ : Unit) => output ∈ readOutputLanguage shape)
      (portAwareReadRoundError shape)

/-- **The port-aware read check's ledger term.** Along any execution the errors sum to at most
$3(a+t)/2^{128}$. -/
def PortAwareReadPathErrorLe : Prop :=
  ∀ (shape : ReadShape) (path : Path (portAwareReadProtocolSpec shape)),
    ∑ node ∈ challengeNodesOn oracleRoles (portAwareReadProtocolSpec shape) path,
        portAwareReadRoundError shape node
      ≤ 3 * ((shape.addressBits : ℝ≥0∞) + shape.cycleBits) / (2 : ℝ≥0∞) ^ 128

/-- With every coordinate fixed, the read summand's claim holds exactly when the claimed sum is
the verifier's final formula `readTerminal` in the true openings. -/
def PortAwareReadTerminalClaimIff : Prop :=
  ∀ (shape : ReadShape) (protectedWords : List (ℕ × ℕ)) (challenges : ReadChallenges shape)
    (claimedSum : F128) (point : FixedPoint (shape.addressBits + shape.cycleBits) 0)
    (tables : ReadColumn shape.ports shape.writers →
      Fin (2 ^ (shape.addressBits + shape.cycleBits)) → F128),
    ((claimedSum, point), tables) ∈
        (readSummand shape protectedWords challenges).language ![0, 1] 0 ↔
      readTerminal shape protectedWords challenges point.point
        (readOpeningsAt shape point tables) = claimedSum

/-- **The port-aware read check's final check is the Rust read formula.** On every transcript of
Sum-check rounds followed by the openings, the verifier of `portAwareRead` passes every check exactly when
the rounds pass theirs and the final claim equals the Rust formula `portAwareReadExpected`, and it
outputs the final point with the openings.
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic::output_expression` -/
def PortAwareReadFinalCheckMatchesRust : Prop :=
  ∀ (shape : ReadShape) (protectedWords : List (ℕ × ℕ)) (challenges : ReadChallenges shape)
    (statement : F128 × (readSummand shape protectedWords challenges).Stmt
      (shape.addressBits + shape.cycleBits))
    (tables : ReadColumn shape.ports shape.writers →
      Fin (2 ^ (shape.addressBits + shape.cycleBits)) → F128)
    (rounds : OracleTranscript
      (cubicCodec.sumcheckProtocolSpec (shape.addressBits + shape.cycleBits)))
    (openings : ReadOpenings shape.ports shape.writers),
    let roundEvaluation := ((readSummand shape protectedWords challenges).sumcheckWith ![0, 1]
      cubicCodec (shape.addressBits + shape.cycleBits) Unit statement).eval tables rounds
    let evaluation := (portAwareRead shape protectedWords challenges statement).eval tables
      (Generic.Transcript.append
        (cubicCodec.sumcheckProtocolSpec (shape.addressBits + shape.cycleBits))
        (fun _ => openingsProtocolSpec (ReadOpenings shape.ports shape.writers)) rounds
        ⟨openings, ⟨⟩⟩)
    ((∀ check ∈ evaluation.1, check.holds = true) ↔
      (∀ check ∈ roundEvaluation.1, check.holds = true) ∧
        roundEvaluation.2.1.1 = portAwareReadExpected shape protectedWords challenges
          (FixedPoint.point roundEvaluation.2.1.2) openings) ∧
    evaluation.2 = ((roundEvaluation.2.1.2, openings), roundEvaluation.2.2)

/-- **A successful replay of the read member refines the port-aware read check.** If replaying
`portAwareReadReplay` (the executable rounds and the Rust read formula) on the challenge list
`drawn` accepts with round challenges `point`, then the verifier of `portAwareRead`, on the same
compressed messages and challenges and the same openings, passes every check, outputs the point
and the openings, and leaves the attached columns unchanged. The executable read stage
`Verifier.Stages.Memory.Read.run` has no ports yet. -/
def PortAwareReadReplayRefines : Prop :=
  ∀ (shape : ReadShape) (protectedWords : List (ℕ × ℕ)) (challenges : ReadChallenges shape)
    (claim : F128) (messages : Vector (CompressedRound 3) (shape.addressBits + shape.cycleBits))
    (nonces : NonceSchedule (shape.addressBits + shape.cycleBits) 3)
    (openings : ReadOpenings shape.ports shape.writers)
    (tables : ReadColumn shape.ports shape.writers →
      Fin (2 ^ (shape.addressBits + shape.cycleBits)) → F128)
    (drawn : List F128) (point : Vector F128 (shape.addressBits + shape.cycleBits))
    (unused : List F128),
    (portAwareReadReplay shape protectedWords challenges claim messages nonces openings).runReplay
      drawn = .ok (point, unused) →
    let evaluation := (portAwareRead shape protectedWords challenges
        (claim, FixedPoint.initial (shape.addressBits + shape.cycleBits))).eval tables
      (Generic.Transcript.append
        (cubicCodec.sumcheckProtocolSpec (shape.addressBits + shape.cycleBits))
        (fun _ => openingsProtocolSpec (ReadOpenings shape.ports shape.writers))
        (compressedRoundTranscript (shape.addressBits + shape.cycleBits)
          (fun index => messages[index]) (fun index => point[index]))
        ⟨openings, ⟨⟩⟩)
    (∀ check ∈ evaluation.1, check.holds = true) ∧
      evaluation.2 = ((⟨point.toList, by simp⟩, openings), tables)

/-- **Without ports, the read formula is the executable RAM term.** With no reading port and no
writer, `portAwareReadExpected` is the RAM read-checking term $\mathrm{eq}(r_3,r_4)\,\mathrm{RamRa}
\,\mathrm{RamVal}$ of the executable stage's final claim `Verifier.Stages.Memory.Read.expected`,
selected by the batching coefficients $(0, 1, 0)$. -/
def PortAwareReadExtendsNative : Prop :=
  ∀ (admitted : Admitted) {addressBits cycleBits : ℕ} (p : Vector F128 6)
    (r₃ : Vector F128 cycleBits) (τ : Vector F128 addressBits) (γ : Vector F128 3)
    (aRam : Vector F128 addressBits) (r₄ : Vector F128 cycleBits) (ramInitialInput : F128)
    (values : Memory.Read.Values) (protectedWords : List (ℕ × ℕ))
    (protectAddress : Fin addressBits → F128) (protectCoefficient : F128),
    Memory.Read.expected admitted p r₃ τ γ #v[0, 1, 0] aRam r₄ ramInitialInput values =
      portAwareReadExpected ⟨addressBits, cycleBits, 0, 0⟩ protectedWords
        ⟨fun index => r₃[index], protectAddress, protectCoefficient⟩
        (Fin.append (fun index => aRam[index]) (fun index => r₄[index]))
        ⟨values.ramRa, values.ramVal, Fin.elim0, Fin.elim0⟩

/-- **The read projection preserves every partial claim.** Appending the read openings and
the final RAM claim gives a true value input exactly when those reports and the earlier
pending claims all hold. In particular a correct read cannot repair a false record target. -/
def ReadMemberProjects : Prop :=
  ∀ (config : PortConfig) (input : ReadInput config) (data : config.Oracle.Data),
    (∀ (remaining : ℕ) (fixed : FixedPoint (config.logK + config.logT) remaining)
        (claimedSum : F128),
      (((claimedSum, fixed), data) ∈ input.readMember.language ![0, 1] remaining ↔
        ((claimedSum, fixed), input.columns data) ∈
          (readSummand config.shape config.protectedWords input.challenges).language
            ![0, 1] remaining)) ∧
    ∀ (output : FixedPoint (config.logK + config.logT) 0 ×
        ReadOpenings config.plan.readers config.plan.writers) (ramFinal : F128),
      let updated := input.withOpenings output ramFinal
      (updated, data) ∈ valueInputLanguage config ↔
        input.Pending data ∧ (output, input.columns data) ∈ readOutputLanguage config.shape ∧
        ramFinal = updated.memoryAt data (2 ^ config.logT)

/-- **The value check tests a linear combination of two discrepancies.** At the read check's
final point $(a_{\rm ram}, r_4)$, the prover reports a protected value $Z$ and a final RAM value.
Neither claim need be correct. The value check uses the protection weight
$w=\gamma\,\tilde C(a_{\rm ram})$ recomputed from the mask, as in
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::output`.
Its input claim holds exactly when the discrepancies from the true protected value and the
final RAM history cancel at the coefficients $\gamma_V$ and $\gamma_F$.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::input_expression` -/
def ReadOutputFeedsValue : Prop :=
  ∀ {plan : Occupancy} {logK logT : ℕ} {recordBits : Family → ℕ}
    (trace : PortTrace plan logK logT recordBits) (protectedWords : List (ℕ × ℕ))
    (comparisons : (port : Fin plan.readers) → ComparisonDraw (recordBits (plan.family port)))
    (vector : ProtectionVector plan logK) (b : Fin 6 → F128) (point : FixedPoint (logK + logT) 0)
    (reported : ReadOpenings plan.readers plan.writers) (reportedFinal γV γF : F128),
    let shape := straddleShape plan logK logT
    let draws := ProtectionVector.draws (plan := plan) (logK := logK) vector
    let trueRead := readOpeningsAt shape point (readColumnsOf trace protectedWords comparisons draws b)
    let aRam : Fin logK → F128 := readAddressPoint shape point.point
    let initialValue := ∑ word : Fin (2 ^ logK),
      Protocol.eq aRam (bits word) * lift (trace.initial word) b
    let trueFinal := ∑ word : Fin (2 ^ logK),
      Protocol.eq aRam (bits word) * lift (trace.history (2 ^ logT) word) b
    (((γV * reported.value + γF * reportedFinal + (γV + γF) * initialValue, FixedPoint.initial logT),
        valueColumnsAt trace aRam b) ∈
      (valueSummand logT plan.writers ⟨readCyclePoint shape point.point, γV, γF,
        draws.coefficient * tableValue (maskTable logK protectedWords) aRam⟩).language ![0, 1]
        logT ↔
      γV * (reported.value - trueRead.value) + γF * (reportedFinal - trueFinal) = 0)

/-- **The value projection preserves every partial claim.** The value check replaces only
the protected value and final RAM claims. The record targets and other read
openings remain pending even when the prover reports the correct value openings. -/
def ValueMemberProjects : Prop :=
  ∀ (config : PortConfig) (input : ValueInput config) (coefficients : Fin 2 → F128)
    (data : config.Oracle.Data),
    (∀ (remaining : ℕ) (fixed : FixedPoint config.logT remaining) (claimedSum : F128),
      (((claimedSum, fixed), data) ∈ (input.valueMember coefficients).language ![0, 1] remaining ↔
        ((claimedSum, fixed), input.columns data) ∈
          (valueSummand config.logT config.plan.writers (input.challenges coefficients)).language
            ![0, 1] remaining)) ∧
    ∀ (cycle : FixedPoint config.logT 0) (openings : ValueOpenings config.plan.writers),
      (⟨input, coefficients, cycle, openings⟩, data) ∈ valueMemberOutputLanguage config ↔
        input.Pending data ∧ openings = valueOpeningsAt cycle (input.columns data)

/-- **Completeness of the RAM value fold.** True read and final RAM claims give the
value Sum-check input at every pair of coefficients. The other claims remain pending. -/
def ValueCoefficientComplete : Prop :=
  ∀ (config : PortConfig)
    (oracle : StatefulOracle unifSpec
      (challengeSpec oracleRoles coefficientPairProtocolSpec)),
    (Choreo.oracleReduction (valueCoefficientDraw config)).completeness oracle
      (withoutWitness (valueInputLanguage config))
      (withoutWitness (valueCoefficientLanguage config)) 0

/-- **Round-by-round soundness of the RAM value fold.** If either reported value is false,
a uniform pair cancels the two discrepancies with probability at most $1/2^{128}$. -/
def ValueCoefficientRoundByRoundSound : Prop :=
  ∀ (config : PortConfig),
    (Choreo.oracleVerifier (valueCoefficientDraw config)).rbrSoundness
      (valueInputLanguage config) (valueCoefficientLanguage config)
      valueCoefficientRoundError

/-- **Round-by-round knowledge soundness of the RAM value fold.** The same node error
applies with the committed data attached and empty prover states. -/
def ValueCoefficientKnowledgeSound : Prop :=
  ∀ (config : PortConfig),
    (Choreo.oracleVerifier (valueCoefficientDraw config)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ valueInputLanguage config)
      (fun _ _ output (_ : Unit) => output ∈ valueCoefficientLanguage config)
      valueCoefficientRoundError

/-- **The native coefficient pair contributes one linear term to the value ledger.** -/
def ValueCoefficientPathErrorLe : Prop :=
  ∀ path : Path coefficientPairProtocolSpec,
    ∑ node ∈ challengeNodesOn oracleRoles coefficientPairProtocolSpec path,
        valueCoefficientRoundError node
      ≤ 1 / (2 : ℝ≥0∞) ^ 128

/-- **The initial history is the public input plus the program image.** At the same address
and bit points, the value member's public evaluation agrees with the execution before cycle
zero and with the sum of the two executable evaluations. Admission fixes both tables.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::from_upstream_with_evaluators` -/
def InitialMemoryMatchesExecutable : Prop :=
  ∀ (config : PortConfig) (input : ValueInput config) (data : config.Oracle.Data)
    (native : Memory.Value.In config.logK config.logT),
    native.aRam = Vector.ofFn input.address →
    native.p = Vector.ofFn input.read.claims.router.bitPoint →
    let admitted := config.admitted
    let evaluation := WordEvaluation.new native.aRam.toArray native.p.toArray
    input.initialMemory = input.memoryAt data 0 ∧
      input.initialMemory = evaluation.segment admitted.io.inputIndex admitted.statement.inputs +
        Memory.Value.ramInitialImage admitted native

/-- **The value replay uses both reported claims in the native order.** The executable
input must carry the same claims and points and the input evaluation from `Memory.Read.run`.
The verifier computes the image evaluation from the admitted program. The resulting
`ramInput` is the member's target, with all earlier reports and the witness unchanged.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic` -/
def ValueCoefficientReplayRefines : Prop :=
  ∀ (config : PortConfig) (input : ValueInput config) (data : config.Oracle.Data)
    (native : Memory.Value.In config.logK config.logT)
    (drawn : List F128) (coefficients : Fin 2 → F128) (unused : List F128),
    native.ramVal = input.openings.value → native.ramFinal = input.ramFinal →
    native.aRam = Vector.ofFn input.address →
    native.p = Vector.ofFn input.read.claims.router.bitPoint →
    native.ramInitialInput = (WordEvaluation.new native.aRam.toArray native.p.toArray).segment
      config.admitted.io.inputIndex config.admitted.statement.inputs →
    valueCoefficientReplay.runReplay drawn = .ok (coefficients, unused) →
    let evaluation := (valueCoefficientDraw config input).eval data ⟨coefficients, ⟨⟩⟩
    drawn = coefficients 0 :: coefficients 1 :: unused ∧
      (∀ check ∈ evaluation.1, check.holds = true) ∧
      evaluation.2 = ((input, coefficients), data) ∧
      Memory.Value.ramInput native (Memory.Value.ramInitialImage config.admitted native)
        (coefficients 0) (coefficients 1) = input.target coefficients

/-! ## The port-aware value check -/

/-- **Completeness of the port-aware value check.** For every challenge oracle, an honest prover
whose value columns sum to the claimed value makes the verifier accept with probability one, and
its openings are the columns' values at the final point. -/
def PortAwareValueComplete : Prop :=
  ∀ (logT writers : ℕ) (challenges : ValueChallenges logT)
    (oracle : StatefulOracle unifSpec
      (challengeSpec oracleRoles (portAwareValueProtocolSpec logT writers))),
    (Choreo.oracleReduction (portAwareValue logT writers challenges)).completeness oracle
      (withoutWitness ((valueSummand logT writers challenges).language ![0, 1] logT))
      (withoutWitness (valueOutputLanguage logT writers)) 0

/-- **Round-by-round soundness of the port-aware value check**, from the claims that the value
summand sums to the claimed value to `valueOutputLanguage`, with uniform challenges and the error
`portAwareValueRoundError`: $4/2^{128}$ for each of the $t$ round challenges. -/
def PortAwareValueRoundByRoundSound : Prop :=
  ∀ (logT writers : ℕ) (challenges : ValueChallenges logT),
    (Choreo.oracleVerifier (portAwareValue logT writers challenges)).rbrSoundness
      ((valueSummand logT writers challenges).language ![0, 1] logT)
      (valueOutputLanguage logT writers)
      (portAwareValueRoundError logT writers)

/-- **Round-by-round knowledge soundness of the port-aware value check**, with the same
languages, empty witnesses and the error `portAwareValueRoundError`. -/
def PortAwareValueKnowledgeSound : Prop :=
  ∀ (logT writers : ℕ) (challenges : ValueChallenges logT),
    (Choreo.oracleVerifier (portAwareValue logT writers challenges)).rbrKnowledgeSoundness
      (fun input (_ : Unit) =>
        input ∈ (valueSummand logT writers challenges).language ![0, 1] logT)
      (fun _ _ output (_ : Unit) => output ∈ valueOutputLanguage logT writers)
      (portAwareValueRoundError logT writers)

/-- **The port-aware value check's ledger term.** Along any execution the errors sum to at most
$4t/2^{128}$. -/
def PortAwareValuePathErrorLe : Prop :=
  ∀ (logT writers : ℕ) (path : Path (portAwareValueProtocolSpec logT writers)),
    ∑ node ∈ challengeNodesOn oracleRoles (portAwareValueProtocolSpec logT writers) path,
        portAwareValueRoundError logT writers node
      ≤ 4 * (logT : ℝ≥0∞) / (2 : ℝ≥0∞) ^ 128

/-- With every cycle coordinate fixed, the value summand's claim holds exactly when the claimed
sum is the verifier's final formula `valueTerminal` in the true openings. -/
def PortAwareValueTerminalClaimIff : Prop :=
  ∀ (logT writers : ℕ) (challenges : ValueChallenges logT) (claimedSum : F128)
    (point : FixedPoint logT 0) (tables : ValueColumn writers → Fin (2 ^ logT) → F128),
    ((claimedSum, point), tables) ∈ (valueSummand logT writers challenges).language ![0, 1] 0 ↔
      valueTerminal challenges point.point (valueOpeningsAt point tables) = claimedSum

/-- **The port-aware value check's final check is the Rust value formula.** On every transcript
of Sum-check rounds followed by the openings, the verifier of `portAwareValue` passes every check
exactly when the rounds pass theirs and the final claim equals the Rust formula
`portAwareValueExpected`, and it outputs the final point with the openings.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::output_expression` -/
def PortAwareValueFinalCheckMatchesRust : Prop :=
  ∀ (logT writers : ℕ) (challenges : ValueChallenges logT)
    (statement : F128 × (valueSummand logT writers challenges).Stmt logT)
    (tables : ValueColumn writers → Fin (2 ^ logT) → F128)
    (rounds : OracleTranscript (quarticCodec.sumcheckProtocolSpec logT))
    (openings : ValueOpenings writers),
    let roundEvaluation := ((valueSummand logT writers challenges).sumcheckWith ![0, 1]
      quarticCodec logT Unit statement).eval tables rounds
    let evaluation := (portAwareValue logT writers challenges statement).eval tables
      (Generic.Transcript.append (quarticCodec.sumcheckProtocolSpec logT)
        (fun _ => openingsProtocolSpec (ValueOpenings writers)) rounds ⟨openings, ⟨⟩⟩)
    ((∀ check ∈ evaluation.1, check.holds = true) ↔
      (∀ check ∈ roundEvaluation.1, check.holds = true) ∧
        roundEvaluation.2.1.1 = portAwareValueExpected challenges
          (FixedPoint.point roundEvaluation.2.1.2) openings) ∧
    evaluation.2 = ((roundEvaluation.2.1.2, openings), roundEvaluation.2.2)

/-- **A successful replay of the value member refines the port-aware value check.** If replaying
`portAwareValueReplay` (the executable rounds and the Rust value formula) on the challenge list
`drawn` accepts with round challenges `point`, then the verifier of `portAwareValue`, on the same
compressed messages and challenges and the same openings, passes every check, outputs the point
and the openings, and leaves the attached columns unchanged. The executable value stage
`Verifier.Stages.Memory.Value.run` has no port writers yet. -/
def PortAwareValueReplayRefines : Prop :=
  ∀ (logT writers : ℕ) (challenges : ValueChallenges logT) (claim : F128)
    (messages : Vector (CompressedRound 4) logT) (nonces : NonceSchedule logT 4)
    (openings : ValueOpenings writers) (tables : ValueColumn writers → Fin (2 ^ logT) → F128)
    (drawn : List F128) (point : Vector F128 logT) (unused : List F128),
    (portAwareValueReplay challenges claim messages nonces openings).runReplay drawn =
      .ok (point, unused) →
    let evaluation := (portAwareValue logT writers challenges
        (claim, FixedPoint.initial logT)).eval tables
      (Generic.Transcript.append (quarticCodec.sumcheckProtocolSpec logT)
        (fun _ => openingsProtocolSpec (ValueOpenings writers))
        (compressedRoundTranscript logT (fun index => messages[index]) (fun index => point[index]))
        ⟨openings, ⟨⟩⟩)
    (∀ check ∈ evaluation.1, check.holds = true) ∧
      evaluation.2 = ((⟨point.toList, by simp⟩, openings), tables)

/-- **Without port writers, the value formula is the executable RAM term.** With no writer,
`portAwareValueExpected` is the RAM term of the executable stage's final claim
`Verifier.Stages.Memory.Value.expected`, selected by the batching coefficients $(0, 1)$. -/
def PortAwareValueExtendsNative : Prop :=
  ∀ {logT : ℕ} (γv γf protectionWeight : F128) (r₅ r₄ : Vector F128 logT)
    (values : Memory.Value.Values),
    Memory.Value.expected γv γf 0 1 protectionWeight r₅ r₄ values =
      portAwareValueExpected (writers := 0) ⟨fun index => r₄[index], γv, γf, protectionWeight⟩
        (fun index => r₅[index]) ⟨values.ramRa, values.store, values.inc, Fin.elim0⟩

/-- **The value claim is the RAM history with port writes.** Take the value check's columns at a
RAM word $k$ and a Boolean bit point built from the native accesses and the store records
(`valueColumnsOf`), any coefficients $\gamma_V$, $\gamma_F$, any protection weight $w$ and a
Boolean read cycle $r_4$. The value summand then sums to the claimed value exactly when the claim
is
$$\gamma_V\bigl(\mathrm{lift}_b(M_{r_4}[k])+w\,\mathrm{Store}(r_4)\,\mathrm{lift}_b(\mathrm{Inc}(r_4))
\bigr)+\gamma_F\,\mathrm{lift}_b(M_{2^t}[k])+(\gamma_V+\gamma_F)\,\mathrm{lift}_b(M_0[k]),$$
where $M$ is the strict-prefix history `ramHistory` with native and port writes. The value
component is the corrected history that the read check's $Z$ states when $w=\gamma C(k)$, and the
final component is RAM after the last cycle.
`docs/book/src/04-families.md` -/
def ValueClaimIsHistory : Prop :=
  ∀ (logT logK : ℕ) (accesses : Fin (2 ^ logT) → NativeAccess) (records : List StraddleRecord)
    (initial : Fin (2 ^ logK) → BitVec 64) (address : Fin (2 ^ logK)) (bit : Fin (2 ^ 6))
    (readCycle : Fin (2 ^ logT)) (γV γF w claimedSum : F128),
    ((claimedSum, FixedPoint.initial logT), valueColumnsOf accesses records address (bits bit)) ∈
        (valueSummand logT 1 ⟨bits readCycle, γV, γF, w⟩).language ![0, 1] logT ↔
      claimedSum =
        γV * (lift (ramHistory initial (nativeWrite accesses) records readCycle.val address)
            (bits bit) +
          w * (if (accesses readCycle).isStore then 1 else 0) *
            lift (accesses readCycle).inc (bits bit)) +
        γF * lift (ramHistory initial (nativeWrite accesses) records (2 ^ logT) address)
          (bits bit) +
        (γV + γF) * lift (initial address) (bits bit)

/-- **The history is the machine's RAM after each cycle.** Let the history before cycle `cycle`
be the RAM of the machine state `state`, and let the cycle's native write be the difference
between `state`'s RAM and the RAM of the native row update `post`. Let the store records naming
the cycle be none (`record = none`), or odd in number and agreeing on their first word and
increments with the record `agreed` (`record = some agreed`), as records agreeing with the cycle
are. Then the history after the cycle is the RAM of `Configured.postWithRecord`, which applies the
record's increments to words $A$ and $A+1$ after `post`. -/
def HistoryAppliesAgreedRecord : Prop :=
  ∀ {plan : Occupancy} {logK logT : ℕ} {recordBits : Family → ℕ}
    (trace : PortTrace plan logK logT recordBits)
    (cycle : ℕ) (state : State (2 ^ logK)) (row : BytecodeRow) (base : BaseWords)
    (parts : SourceParts) (indexInside : parts.ramIndex.toNat < 2 ^ logK)
    (record : Option StraddleRecord),
    (match record with
      | none => StraddleRecord.recordsAt trace.storeRecords cycle = []
      | some agreed => agreed ∈ StraddleRecord.recordsAt trace.storeRecords cycle ∧
          (StraddleRecord.recordsAt trace.storeRecords cycle).length % 2 = 1 ∧
          ∀ other ∈ StraddleRecord.recordsAt trace.storeRecords cycle,
            other.baseWord = agreed.baseWord ∧ other.increment = agreed.increment) →
    trace.history cycle = state.ram →
    (∀ word, nativeWrite trace.accesses cycle word =
      state.ram word ^^^ (post state row base parts indexInside).ram word) →
    trace.history (cycle + 1) =
      (Configured.postWithRecord state row base parts indexInside record).ram

end BinaryJoltQed.Piop.Straddle
