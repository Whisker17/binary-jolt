# Binary Jolt Keccak transcript wrapper

This crate runs the Binary Jolt Keccak GKR reduction in the caller’s transcript.
It supports depth 12 and k=9–32, with one reduction over the joint record domain
of the declared Keccak partitions.
It implements the transcript contract in [Precompile families](../../docs/book/src/04-families.md),
with the grinding sites in [Soundness parameters](../../docs/book/src/07-soundness.md).
The default build verifies the reduction. Enable `prover` to generate
witnesses and proofs and to search for nonces with `jolt-transcript`.

Use this sequence:

1. Fix S12, the words that determine S0 and the written lanes of O before
   sampling the instance point. In Binary Jolt, S12 is a committed checkpoint
   table. S0 is derived: the flavour's initialization constants XORed with
   the pre-call RAM words of the ports that the flavour reads. Only the
   written lanes of O are post-call RAM words. The trace root fixes all of
   these words.
2. Construct `PermutationStatement::new(shape, output)` with `Shape::new(k, 12)`
   and `OutputClaim` (`src/wrapper.rs`). It rejects any depth other than 12 and
   an instance point whose length is not k. The instance is the externally
   sampled full k-coordinate record point; the 25 output lanes are evaluations
   of packed output words there.
3. With `prover`, call `prove(&mut transcript, &statement, &witness)`.
   Serialize `Proof.messages` and `Proof.nonces` in order; the output lanes are
   carried separately once in the statement.
4. Call `verify(&mut transcript, &statement, &proof)` on the same caller session.
   Both entry points accept the existing `FieldTranscript<F128>`; proving also
   needs `ProverTranscript`. The adapter creates no transcript or child session.
   When the enclosing protocol runs some layers' rounds in its shared tick
   sum-check, use `verify_head` and `verify_tail` with the ticked-layer mask
   instead. Those layers keep their product messages and terminal values, their
   segment and position rounds are absent from `Proof.messages`, and
   `gkr_schedule_with_ticks` and `event_schedule_with_ticks` give the matching
   schedule.
5. Discharge every opening returned in `Claims`. Successful reduction leaves
   unauthenticated middle, input and output obligations. The enclosing
   protocol checks the port link and the records after the reduction, in
   `memory.bytecode` and `reduce`; those checks belong to it, not to this crate.

`event_schedule(shape)` exposes the pinned native calls as phase/action data for
K6's ledger. The adapter checks each label, observation and sample against this
schedule, or against `event_schedule_with_ticks` when layers are ticked,
validates the native shape and output binding, and requires completion.
Before native binding it absorbs the wrapper label and then the k coordinates of
the instance point. Labels use a label-kind word `1` and the normal
length-framed `append_bytes` encoding. Native field observations use a field-kind
word `2` followed by the canonical 16-byte F128 encoding.
All integers/field limbs are little-endian.

The six initial challenges share one 4-bit nonce, and the six final slice
challenges share one 3-bit nonce. All other challenges have their own nonce.
Each uses `public_grind`/`check_public_grind`: absorb a nonce word, squeeze the
independent eight-byte check word, then draw the ordinary uniform challenge(s).
There is no seed phase or observation inside a protected vector. The proof's
nonce stream holds one little-endian `u64` word per positive site, without an
additional count; the schedule fixes its length. Each word must lie below
`2^(bits+7)` for its site's difficulty. Missing, extra, out-of-range and failing
nonces are rejected.

A product sample in a proper subfield is
redrawn with `transcript.challenge()` up to three times. The adapter admits a
redraw only directly after a product sample and records `Error::Transcript`
anywhere else. A redraw has no nonce and no schedule event, so the message and
nonce counts do not change. Four subfield draws return
`Error::Prove(ProveError::SubfieldChallenge)` and no partial proof.
Any error invalidates the partially advanced caller transcript; discard it.

The verifier runs the one reduction before `spartan.outer`, inside the shared
tick sum-check when ticks are shared (`binary-jolt-verifier`, `bitz/front.rs`),
checks each nonce at the difficulty fixed by its phase, and includes canonical
nonce bytes in the wire inventory. This crate does not admit Keccak in ZK mode.

The reduction uses Binary Jolt’s `F128` field, with polynomial basis modulo
`x^128 + x^7 + x^2 + x + 1`. The wire stores the low 64-bit limb first and
encodes each limb in little-endian order.

Run `cargo nextest run -p binary-jolt-keccak-gkr --features prover,test-utils`
for the frozen field vectors and reduction tests. Run
`cargo nextest run -p binary-jolt-keccak --all-features` for the schedule and nonce
inventory, honest round trip, mutation rejection, zero batch coefficients, and
forced proper-subfield redraws at all twelve layers.
Run `python3 crates/binary-jolt-keccak/tests/check_verify_only.py` to check that
the default verifier build excludes Rayon, tracing and the GKR prover.
Local build-slot tooling can be supplied after `--` to that Python check.

The verifier's opt-in `keccak-precompile` feature lowers Merkle hashes and
`jolt-transcript` digests through `jolt-platform::keccak::hash`. RV64 uses
`KECCAKF_XOR` for rate blocks and the selected 64-byte flavour for Merkle nodes.
The overwrite transcript duplex uses `KECCAKF`. Host execution preserves the
selected SHA3-256 or Keccak-256 digest and does not execute custom instructions.
The shared streaming sponge handles byte tails and exact rate multiples.

## Updating the native source census

The model in [`src/census.rs`](src/census.rs) covers the depth-12 Keccak GKR
reduction. Each layer's product-point subfield test costs 64 squares, which the
model reports apart from F128 products. The layer check uses separate 64-entry
bit and 32-entry lane equality tables. The middle and input slot openings contract lane and segment weights
directly. The profile's `slot_rows_fields` and `slot_first_fold_fields` report
zero. Its slot traffic counters cover the equality tables and the segment and
lane contractions. The transcript counters report absorbed and squeezed bytes
across the wrapper interface. The caller's 128-byte duplex rate determines
permutation work outside that byte inventory.

When a source pin fails, reconcile the model's operation counts and buffer
lifetimes with the changed source. From the repository root, compute the
SHA-256 of each file included by `source_model_is_pinned_to_the_verifier_it_counts`
in [`src/census/tests.rs`](src/census/tests.rs).

```sh
gkr=crates/binary-jolt-keccak-gkr/src
shasum -a 256 "$gkr/verify.rs" "$gkr/verify/weights.rs" "$gkr/claims.rs" \
  "$gkr/primitives/multilinear.rs" "$gkr/keccak.rs" "$gkr/transcript.rs"
```

`inversion_cost_matches_f128` pins only the body of the shared generic
`inverse` in `crates/jolt-algebra/src/binary/mod.rs` of the locked Jolt
checkout, trimmed of surrounding whitespace, and checks that `F128::inverse`
delegates to it. `python3 -B scripts/locked_jolt.py` prints that checkout's
path. When the guard fails, recompute the body digest from the repository root:

```sh
jolt="$(python3 -B scripts/locked_jolt.py)"
JOLT="$jolt" python3 -c 'import hashlib, os, pathlib
s = pathlib.Path(os.environ["JOLT"], "crates/jolt-algebra/src/binary/mod.rs").read_text()
sig = "fn inverse<F: Field + CanonicalEncoding>(value: F) -> Option<F> {"
print(hashlib.sha256(s.split(sig, 1)[1].split("\n}", 1)[0].strip().encode()).hexdigest())'
```

Update the affected digests and census expectations. Run the `test(census::tests::)`
filter with `prover` enabled to include the verified nonce inventory. Cross-check
the native wire, site and grinding counts with
`python3 -B scripts/binary_jolt_keccak_check.py --check-fixtures`.

The [third-party notices](../../THIRD_PARTY_NOTICES.md) record the Keccak GKR
reduction’s origin and licences.
