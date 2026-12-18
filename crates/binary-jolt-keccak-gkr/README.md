# Keccak GKR over GF(2^128)

This crate reduces a batch of Keccak-f[1600] permutations to authenticated
evaluations of a binary boundary-state table. It is for callers that supply a
cryptographic challenger and a commitment scheme. Successful `verify` returns
commitment obligations; authenticate every returned claim before accepting.

The implementation is derived from leanVM's
`crates/keccak_gkr` and its verifier at
[`5bd58de3`](https://github.com/leanEthereum/leanVM/tree/5bd58de304ed6b4525a59ebdcee6a79f19d83dff),
with earlier kernel ports through
[`dd51f0f5`](https://github.com/leanEthereum/leanVM/tree/dd51f0f5e29461b1ea43f79d8e4bb079265b5ddc).
It retains the sixteen-instance reverse multiplication-friendly embedding,
backwards layers, and independent verifier equations. `OutputClaim::of_inputs`, the
claim helper for tests and benchmarks, computes output claims by permuting one state
per call to `binary_jolt_keccak_f::permute_one`. Rayon parallelizes the calls across
inputs. The native prover instead evaluates the output lanes from its tables
(`binary-jolt-prover`'s `stages/link/keccak.rs`). [Third-party notices](../../THIRD_PARTY_NOTICES.md)

The layer sum-checks follow leanVM's [normalized equality rounds](https://github.com/leanEthereum/leanVM/commit/41e89f2e50fd452529dda9a58778e87427e0d58e):
each pack/segment round sends the cofactor without the equality prefix of the
rounds before it, so the verifier continues from `q(rho)` and the position rounds
and terminal check carry no prefix factor.

The CPU prover also ports leanVM’s [boundary-state rebuild](https://github.com/leanEthereum/leanVM/commit/5bee2b12a69ac2fdfea23231ba18c10c5a8d3a6d),
[two-round fold](https://github.com/leanEthereum/leanVM/commit/28dcbbcbfa36555ce7cd8dedbc2c2cb79cd68c7a),
and GFNI Skip kernels for [AVX-512](https://github.com/leanEthereum/leanVM/commit/ce8ec4ff973c82c8a038516a39a8911ef81bf224)
and [AVX2](https://github.com/leanEthereum/leanVM/commit/1e674918a76c8bd86284ba9443556b646309b96e).

## Use the reduction

1. Construct `Shape::new(log_instances, depth)`. The padded dimension is 9 through
   32 inclusive (`Shape::MIN_LOG_INSTANCES..=Shape::MAX_LOG_INSTANCES`): 512 to
   2^32 permutations, or 64 to 2^29 records with eight permutations each. The
   range does not depend on the host. The prover returns `ProveError::Memory`
   when the host cannot size or reserve the extent and layer scratch for the
   chosen dimension. The proof-message buffer is an ordinary allocation, so a
   failure there aborts like any other Rust allocation failure.
   Depth must be a nonzero divisor of 24. All batches
   use the packed kernels. Non-power-of-two live batches are padded with zero inputs.
2. Call `Witness::generate(shape, inputs)`. Its `committed()` iterator supplies
   the boundary words to encode into your committed binary table. The witness retains
   only these words and its dimensions between calls to `prove`.
3. Commit the output-state bit table used by the enclosing computation too.
   Bind both commitment digests to your challenger, then sample the instance
   point. Externally supplied points must also have been sampled uniformly
   after commitment; bind them explicitly.
4. Supply the 25 output lane evaluations in `OutputClaim`. `of_inputs` computes
   the honest evaluations when the caller does not already have them.
5. Call `prove` to obtain messages and `Claims`. Replay them with `verify`,
   the same shape and `OutputClaim`. `Shape::proof_len()` gives the exact
   number of proof field elements. The CPU prover keeps one sliced state per
   segment and block, seeds it from the committed boundary states and steps it
   back one round per layer. Each block of 512 inputs uses 12,800 `u64` words per
   segment for this state. All wholly padded blocks share one such block.
6. Authenticate the returned `middle` (when present) and `inputs` openings
   against the boundary-state binary table, and `output` against the committed
   output-state bit table. All are ordinary multilinear evaluations; no caller
   conversion algebra is needed.

Both entry points bind the protocol domain, shape, and all 25 output lanes
before their first challenge. Verification checks exhaustion of the message
stream internally. The `Challenger` contract requires uniform challenges
conditioned on all prior observations, with injective and domain-separated
observation encodings.

[`tests/consumer.rs`](tests/consumer.rs) demonstrates commitment-digest binding,
proving, verification, and direct evaluation of every bit-table obligation, including tampered-bit rejection in
the bridge's packed state layout. It uses a test commitment and no PCS.

## Commitment layout and returned claims

The word iterator has `2^(log_instances + slot_log)` entries. Word
`slot * 2^log_instances + instance` contains the 64 bits of
`Q(instance, slot, bit)`. A state uses slot stride 32: lane `l` of segment `m`
is slot `32*m+l`. The honest witness writes zeros in lanes 25 through 31
and padded segments. These slots must be zero in the committed layout; the
reduction does not constrain them. Enforcing this is the commitment layer's
responsibility.

Opening points use LSB-first coordinates: instance, lane, segment, then bit.
A caller with MSB-first storage permutes coordinates to match that storage.
The middle-state and output-state word tails and the input slice batch are performed inside the
crate, so consumers need no word-to-bit conversion or slice-batching algebra.
The middle claim is absent at depth 24. At depth 12 the two openings refer to
the same boundary table containing permutation inputs and states after round 12.
The `output` opening has coordinates `instance || lane_point || word_tail`
and authenticates the caller's output-state bit table (32 slots, without a
segment coordinate). It completes the connection of the incoming lane values
to the output table; the caller still authenticates this opening with its PCS.

The semantic changes from leanVM are the GHASH polynomial-basis field,
two-limb elements, polynomial-basis words instead of subfield words, slot stride
32, caller-owned challenger, the `lane_point()` accessor, the output-table opening,
and the in-crate bit-table obligations replacing ring switching. The transcript,
with domain label `binary-jolt-keccak-gkr-v1`, also binds the shape and outputs,
samples the final slice point inside the crate, and redraws proper-subfield
product points.
The `Challenger::redraw` call takes one more challenge from the same transcript
state, with no observation or grinding.

## Security and failure boundaries

For the appendix's depth-12 profile, the interactive reduction error is
at most `(37n+902)/(2^128-2^64)`, where `n = log_instances`. The denominator
accounts for the product point being uniform outside `F_(2^64)`; each layer's
RMFE evaluation error is `46/(2^128-2^64)`. The slice batch adds `6/2^128`;
connecting the supplied lane evaluations to the caller's output table at `instance`
adds at most `5/2^128`. The difference is a nonzero multilinear polynomial in the
five lane coordinates, sampled after the lanes are bound. The fixed word-tail
conversion itself is exact: the appendix's identity
`eq(varpi, z) = gamma^-1 * xi^z` gives the output opening value
`gamma^-1 * sum(l<25, eq(lane_point, l) * lanes[l])`, so it adds no further
error. Commitment errors and the Fiat–Shamir analysis are separate. Other depths
have different layer counts. The reduction can target a 128-bit work factor
under a specified Fiat–Shamir grinding analysis. That analysis, commitment-error
accounting, authentication of every returned claim, and the complete aggregate
composition require separate admission. Caller grinding alone does not admit
the aggregate; this crate makes no such security claim.

Prover and verifier redraw a product challenge with `s^(2^64) = s` up to three
times. If all four draws lie in `F_(2^64)`, the prover returns
`ProveError::SubfieldChallenge` and the verifier `VerifierError::SubfieldChallenge`,
a completeness failure with probability at most `2^-256` per layer. Zero instance
or segment coordinates are supported.
Protocol admission is independent of pointer width; prover allocation checks
are separate.

This reduction does not prove SHAKE absorption, padding, domain suffixes,
chaining between calls, squeeze order, or message encoding. Those connections
and authentication of the claimed output evaluations belong to the caller.
The crate supplies neither a PCS nor a zero-knowledge guarantee.

## Features and checks

The optional `prover` feature enables witness generation, Rayon, and tracing.
The default build provides the serial verifier without Rayon or tracing.
The non-default `test-utils` feature exposes the deterministic `TestChallenger`
for tests only.

```sh
cargo nextest run --release --locked -p binary-jolt-keccak-gkr --all-features
cargo nextest run --release --locked -p binary-jolt-keccak-gkr --no-default-features
```
