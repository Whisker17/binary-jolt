# Non-interactive soundness at the pinned revisions

ArkLib proves adaptive Fiat–Shamir knowledge soundness for a plain protocol with grinding.
Its state-restoration theorem gives the per-node bound including verifier completion.
VCVio also bounds disagreements across Merkle checkpoints and batch openings. The remaining
steps include proving that the byte protocol implements those games, simulating the duplex,
recovering leaf contents and extracting a coherent WHIR witness before each dependent draw.

I inspected the local sources at ArkLib `deda46959a269473aa40b40a587028b86041a274`
and VCVio `a67dc14a18c8fb0327b8d23d7207652d5f318c29` against the verifier repository
`9c7f0d209346e1a837bde76ed21d08738f8917f7` with Lean 4.36.0. This is a source audit.
The generic games do not import the candidate security theorems.

## The plain protocol and the extractor

Import `ArkLib.Interactive.Choreo.FiatShamir` for the bridge from `Choreo.Draw`
to `FiatShamir.KnowledgeSoundness`. In namespace `Interactive`,
`Choreo.fiatShamir_knowledgeSoundness_of_rbrKnowledgeSoundness` takes
`V : OracleVerifier p StmtIn StmtOut In Out` for a branching `OracleProtocolSpec`.
It requires uniform challenges, sampleable plain answers, decidable equality on statements
and plain challenge nodes, and a world over the empty ambient interface with nonempty state.
`Choreo.toPlain_rbrKnowledgeSoundness` transports the relation and node errors to
`V.toPlain` using equality of draw probabilities and acceptance on `p.ofPlainTranscript`.
The plain verifier has access to the oracle data. Substituting a root for that data
requires a separate commitment reduction.

* In `Interactive.Security.StateRestoration.Game`, `keyedChallengeSpec S P` maps
  `S × ChallengeNode plainRoles P` to `challengeSpec plainRoles P key.2`.
  Here `S = StmtIn × In.Data` and `P = p.toPlain`. A node specifies the prior
  branches of the protocol tree. The adversary chooses a statement and a path of
  prover messages. The verifier completes the transcript against the same cache.
* The conclusion is `NARG.Verifier.knowledgeSoundness V.toPlain.fiatShamir` over
  `world.prod (.cached _)`, with one straight-line extractor for all budgets.
  A decidable selector on `ℕ ⊕ (PEmpty ⊕ (S × ChallengeNode plainRoles P))`
  must satisfy `∀ key, counts (.inr (.inr key))`. Private uniform coins may be free.
  `IsQueryBoundP` counts each selected prover call, including repeats and discarded
  attempts. Bounds of `e` per node and `k` challenges per path give `(Q + k) * e`.
* For each statement, `Extractor.OutputDecoder` on `ProtocolSpec.narg (Path P)`
  reads an optional claim and an optional witness on acceptance, then converts the
  decoded witness to `WitOut ⟨path, ()⟩`. `FiatShamir.srReadOut` applies this conversion.
  A further `decode` must return `some d` satisfying the source output relation for
  every valid acceptance and related output pair (`hrel`). For a trivial terminal
  relation use a unit witness and prove decoder success. The byte reduction must also
  show that the decoder recognizes every relevant acceptance. The theorem bounds
  probability and gives no running-time bound.

## Grinding and completion

`ArkLib.Interactive.ProtocolSpec.Grind` imports `ProtocolSpec.Insert`.
`ProtocolSpec.withGrinding` takes a plain protocol, a `GrindingCheck` and a nonce
type per challenge node. It inserts a prover nonce and replaces the answer by
`(g c).Word × challengeSpec plainRoles p c`. The new key includes the nonce.
`Verifier.withGrinding_verify` checks all gates and uses `Transcript.dropGrinding`.
`Interactive.Security.RoundByRound.Grind` proves `GrindingCheck.prEvent_pass_and`
for uniform pairs and `prEvent_powWord_pass` for a zero test on `Fin (2 ^ b)`.
At zero bits the pass probability is one. Even an off check inserts a message.
The adapter must justify erasing singleton messages, nonce bounds, disjoint byte
windows and one joint price for all draws under a shared gate.

`ArkLib.Interactive.Security.StateRestoration.Grind` imports the round-by-round
grinding and state-restoration insertion results. For a plain `Verifier ambient p`,
both original and transformed node answers must be sampleable. The selector has the
same form as above with ambient index `ι` and the transformed protocol. Write
`a c = ε c * Pr[pass at c]`. Both `Verifier.srSoundness_withGrinding` and
`Verifier.srKnowledgeSoundness_withGrinding` give

```text
Q * (⨆ c, a c) + ⨆ path, ∑ c ∈ challengeNodesOn plainRoles p path, a c
```

The knowledge theorem uses the original round-by-round relation, the accepted
output decoder after dropping grinding and a nonempty world state.
`srKnowledgeSoundnessWith_withGrinding` instead takes a knowledge state function
`F` with `F.LocallyBounded (challengeQueryImpl plainRoles p) ε` and uses
`F.srExtractorOfInserted (fun _ x => x.2) decode`. The completion sum remains
at `Q = 0`. No later gate discounts an earlier error.

`ArkLib.Interactive.FiatShamir.Grind` imports `FiatShamir.KnowledgeSoundness`,
`Security.StateRestoration.Grind` and `ArkLib.ToVCVio.AcceptedScan`.
`Verifier.fiatShamir_knowledgeSoundness_withGrinding` gives the uniform
`(Q + k) * e` for `a c ≤ e`. The minimum-bit variant uses `e * (2 ^ bits)⁻¹`
for a raw bound `e`. To retain the path sum, instantiate
`Verifier.fiatShamir_knowledgeSoundness_iff_sr_uniform` with the explicit SR
extractor and the same decoder at every budget. The application still needs a
single protocol covering adaptive requests, phase keys and out-of-order queries.
The older `ArkLib.OracleReduction.NARG.FiatShamir.DuplexSponge.Completeness`
results concern honest executions of `ProtocolSpec n`. They give no adaptive
permutation simulator or conversion from permutation calls to phase queries.

## Random oracles

`VCVio.OracleComp.QueryTracking.RandomOracle.Basic` builds
`OracleSpec.randomOracle` from caching and uniform sampling. With decidable key
equality and sampleable answers, the handler stores each fresh answer in
`StateT spec.QueryCache ProbComp`. `VCVio.OracleComp.StatefulOracle.Basic`
provides `cached`, `prod` and `experiment` for private coins and shared state.

`VCVio.OracleComp.QueryTracking.RandomOracle.FreshQuery` imports `DependentTable`,
`RunLog`, `CostModel` and `EvalDist.ProbabilityBounds`. For finite keys and
sampleable fibers and table, `OracleComp.prEvent_uniformTable_update` resamples
one cell of a uniform dependent table without changing any event probability.
`prEvent_randomOracle_le_of_bad_queries_weighted` allows arbitrary decidable keys.
It requires a worst-case cost bound, a bad queried key on every event trace, and
a local bound for **every** table after resampling that key.
`StatefulOracle.prEvent_cached_le_of_bad_queries` in `StatefulOracle.CachedBound`
allows a stateful side oracle and coins at zero weight. The trace proof must find
a bad populated key for every supported initial state and fixed table on which the
execution satisfies the event. A deterministic
replay alone cannot establish the resampling bound.

## Commitments and openings

* `ArkLib.OracleReduction.BCS.Basic` imports functional commitments and sequential
  composition for the older indexed protocol. It defines `ProtocolSpec.renameMessage`
  and gives no BCS security reduction.
* `ArkLib.Commitments.FunctionalCommitment.MerkleBinding` uses the one-message
  Merkle construction, VCVio inductive trees and a birthday bound.
  `FunctionalCommitment.Merkle.fixedClaimBindingAdvantage_le_birthday` starts
  with an empty random-oracle cache over finite sampleable labels with decidable
  equality. For skeleton `s`, `L` fixed claims and at most `b` right-hand hash
  calls including proof producers, the bound is
  `choose(b + L * s.depth, 2) / card α`. Winning means all openings pass and no
  data answers all claims. `JointBinding` gives `FixedClaimBinding.toFunctionBinding`
  under `NoOpeningChallenges` and containment of translated adversaries.
  Existence of consistent data after opening does not fix a prefix witness.
* `VCVio.CryptoFoundations.MerkleTree.Extractability` proves
  `MerkleTreeExtractability.extractability_rom_bound` for a two-phase query bound,
  an addressed node model and a single opening. `BatchExtractability` reduces
  selected paths to individual paths. The stronger import
  `VCVio.CryptoFoundations.MerkleTree.MultiExtractability.StrongBound` proves
  `MerkleTreeMultiExtractability.openingOrEqualRootDisagreement_rom_bound_of_prefixQueryBound`.
  For sequential commitments and a terminal list of batch claims, it bounds accepted
  disagreement with checkpoint extraction or different extracted trees for equal
  roots under the same tag by
  `multiCheckpointROMErrorNumerator nodes checkpoints overhead q / Nat.card Y`.
  It needs finite uniform answers, decidable equality on queries, addresses and
  answers, a `NodeQueryModel` that recovers addresses and ordered child pairs,
  a total prefix query bound, uniform verifier overhead on supported opening lists
  from every private and extractor state (reachable or not),
  and bounds on nodes per tag, total nodes and rounds. The stronger
  `anyCheckpointDisagreement_rom_bound_of_prefixQueryBound` includes disagreement
  with terminal extraction.
* The verifier hashes raw leaves and unprefixed digest pairs under the same suite
  (`crates/binary-jolt-verifier/src/whir/merkle.rs::hash_leaf` and
  `crates/binary-jolt-verifier/src/whir/merkle.rs::hash_node`). A 64-byte leaf
  can share a node preimage. Prove the mapping from sorted positions and siblings
  in `crates/binary-jolt-verifier/src/whir/merkle.rs::verify_multiproof_in` to batch
  openings, account for all interleaved calls, and recover the actual leaf lanes
  from digest queries. The abstract tree labels alone do not give those lanes.
* Under `ArkLib.ProofSystem.Whir`, `ProductEncoding` uses Reed–Solomon codes and
  CompPoly additive NTT cosets. `FoldingRound` imports `Claim` and `ProductEncoding`.
  `FoldingRound.Scalar` and `FoldingRound.Affine` prove `scalar_securityProperties`
  and `affine_securityProperties` over a finite field and finite positions with
  decidable field equality. The affine theorem needs `MulX.Spec` for the encoding.
  The package gives completeness, claim soundness, mutual correlated agreement
  and non-exceptional witness lifting per round. `BatchSchedule`,
  `OutOfDomainSample` and `PositionSampler` give zero-evasion, collision and miss
  bounds for specific samplers. This pin has no end-to-end WHIR extractor for
  `crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream`. Both
  sheet routes, the main and auxiliary commitments, list ambiguity and timing of
  witness recovery still require proofs. Keep opening losses separate from binding.
