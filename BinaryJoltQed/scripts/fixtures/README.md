# Fixture generator

The `bjq-fixtures` crate generates and checks the JSON files in `BinaryJoltQed/fixtures/`
using the public APIs of this repository's Rust crates. `generator/src/main.rs::families`
registers the fixture families and their value hashes. `generator/Cargo.toml` takes binary
crates from this repository and Jolt crates from the same Git revision as the root workspace.
The generator compiles the prover's test support
(`crates/binary-jolt-prover/tests/support/`) as its module `support` with `#[path]`
(`generator/src/runs.rs::support`). The crate has its own empty `[workspace]` table and lockfile,
so the root workspace does not build it.

## Prerequisites

- Rust toolchain pinned in `rust-toolchain.toml`
- Python 3.11 or newer (`scripts/locked_jolt.py` uses `tomllib` from the standard library)

## Generate or check the fixtures

Run either command from this directory.

```sh
./fixtures.sh          # write the fixtures into BinaryJoltQed/fixtures/
./fixtures.sh --check  # compare committed fixture values with freshly generated values
```

Each generated file records `provenance.values_sha256`, the SHA-256 digest of the canonical compact
JSON of its `family` and `fixtures` values (excluding the top-level prose `fixtures.source` note).
`--check` rebuilds the generator from this checkout's Rust crates and the locked upstream Jolt
revision, regenerates every family, and compares each committed file's `family` and `fixtures`
values value by value and by their `values_sha256` digest, rejecting duplicate JSON keys
recursively to match Lean's `Json.parse`. If a committed file records `provenance.values_sha256`,
the checker also validates that digest. It ignores legacy source-tree hashes and changes to
`fixtures.source` prose. For WHIR files it additionally compares every byte, including whitespace.

Run the script by its path in a checkout. Before Cargo runs, it refuses any symbolic link, FIFO,
device or socket from the checkout down to this script, `scripts/`, the generator's manifest,
lockfile and sources, and anywhere under the local inputs (`crates/`, the root `Cargo.toml` and
`Cargo.lock`, `scripts/locked_jolt.py`, and `BinaryJoltQed/scripts/fixtures/`, pruning
`generator/target`); the inputs hold no links, so Cargo never reads a file outside the checkout
through one. In `--check` mode before Cargo builds, and in write mode before running the generator, it also
checks via `scripts/locked_jolt.py` that the root `Cargo.lock` and `generator/Cargo.lock` pin the
same upstream Jolt revision. The binary refuses to run from a checkout other than the one it was
compiled from.
Fixture paths must be real directories ending in regular files: a symbolic link, FIFO, device or
directory at a fixture path is refused before it is opened. A write stages every file under a name
unique to the run and renames them only once all are written. It stops at the first failure and
removes its staging files when it returns or panics, and reports any it cannot remove; a run killed
by a signal leaves its staging files (`.<name>.<pid>.<salt>.<n>.tmp`). If the first rename fails,
the previous set is intact; if a later one fails, the run fails, naming how many files were
replaced, and `--check` fails on the mixed set unless the two runs' files agree. A concurrent
process that swaps a parent directory between the checks and the opens is outside what these checks
guard. Any argument but `--check`, an empty one included, exits with status 2 before anything is
built or written.
CI runs `./fixtures.sh --check`.

## WHIR test input schema

The files `BinaryJoltQed/fixtures/whir/{arithmetic,tree,wire,preamble,stream}.json` share one
schema. `fixtures.sh --check` regenerates all five through `generator/src/main.rs::families`. The
generator calls public Rust APIs and items behind the `test-utils` feature. The three
[rejection files](#whir-rejection-corpus) use the same envelope and add the prover mutation and
verifier dump hooks. The checker regenerates all eight files.

In each file, the `fixtures` object holds `schema` (1), `epoch` (1, the Rust `FORMAT_EPOCH`), `seed` and an ordered `cases` array.
Every file records the same `seed`, the initial
`StdRng` seed of the arithmetic generator. Replay each case from the values it records rather than
regenerating them. Each case has four fields.

| Field | Meaning |
| --- | --- |
| `op`, `id` | The operation and the case name. Together they are unique within the file. |
| `input` | The operation's arguments, or an edit of a named base case (see "Wire and preamble"). |
| `rust` | Rust's result: `value` on success (`null` when Rust returns unit), or `error` on failure, in one of the forms below. |

Rust's failures take five forms.

- A `WhirError` records its variant name in `error` and each of its fields as a separate key, from
  `part`, `expected`, `actual`, `phase`, `level`, `round`, `position` and `id`. `part` and `phase`
  hold Rust variant names.
- In `sample/34`, `sample_weight` returns `None`, which the generator records as
  `{"error": "None"}`.
- The standalone `commitment` and `opening` readers return `None` on malformed bytes. The
  generator records `{"error": "Scheme"}`, the decode error that the scheme check returns for the
  same bytes.
- A `frame` failure records one debug string in `error`, described under "Wire and preamble".
- A `stream` or `stream_count` failure records `error` (`Wire`), `at` (absolute byte offset)
  and `cause` (the Rust decode error variant).

Compare every recorded result field and every array element with the Lean result, except for the
Rust-only guards listed under "Arithmetic".
Where the Lean call returns an `Option`, compare only whether it fails. Lean's `none` from
`nextClaim` matches a recorded `Shape` on `Rounds`, and Lean's `none` from a standalone decode
matches a recorded `Scheme`. Compare fields one by one wherever Lean exposes them.

Integers are JSON numbers. A field element is 32 lowercase hex digits of its raw polynomial word,
most significant digit first, and a duplex lane is 16 hex digits in the same order. Byte strings
and digests use two hex digits per byte, in memory order. Inside wire bytes, a field element takes
the 16 bytes of its raw word, least significant byte first. Positions, indices and offsets start
at zero, and the point of position `x` is the field element whose raw word is `x`. Point
coordinates run from the lowest variable up: coordinate `l` pairs with bit `l` of an index, and
fold round `l` binds bit `l` of the lane index. Suite 1 is SHA3-256 and suite 2 is Keccak-256.
Where present, `log_rows` is the base-2 logarithm of the row count and `set` is the WHIR parameter
set id.

### Arithmetic

| Operation | Inputs and results |
| --- | --- |
| `fold` | Start from claim `sigma` and the `2^k` field elements in `lanes`, where `k` is the length of `rounds`. `form` is `scalar` or `affine`. Each round lists its `message` (`u_0, u_2` in the scalar form, `u_0, u_2, e_0, e_1` in the affine form), its challenge `a`, and `b`, which is `null` in the scalar form. The affine fold uses the point of position `x`. The result lists the claim after each round in `claims` and the folded value in `leaf`. |
| `next_claim`, `fold_leaf` | `next_claim` applies a challenge of one form to a message of the other form. `fold_leaf` folds three lanes, which is not a power of two, with one scalar challenge `a` at position `x`. Both fail with `Shape`. |
| `overflow`, `final_code` | `overflow` evaluates the overflow correction of `h` at position `x` for dimension `c`. `final_code` evaluates the final codeword of the message `values`, for dimensions `c` and `d`, at each entry of `positions` in input order. |
| `sample` | For `n` the length of `q`, `coordinates` lists the first `n` sample coordinates of `z` (`sample_coordinates`) and `weight` is the sample weight of `z` at `q` (`sample_weight`). `sample_weight` accepts at most 33 coordinates, and the 34-coordinate case returns `None`. |
| `batch` | The suffix is `q` without its first `offset` coordinates. Position `positions[i]` has the claimed value `values[i]`, and sample point `z[i]` has `y[i]`. The result holds the `suffix`; `lambda_powers` and `gamma_powers`, which start at exponent one; the sample weights at the suffix of each position's point (`query_weights`) and of each `z[i]` (`sample_weights`); the combined `claim`, `sum_i lambda^(i+1)·values[i] + sum_i gamma^(i+1)·y[i]`; and the combined `weight`, which applies the same powers to the weights. |
| `closing` | Evaluate the multilinear extension of `values` at the suffix of `q` after `offset` coordinates. |
| `partials` | Rust computes the 128 `partials` from `rho`, `row` and `columns`. The generator checks that partial `b` equals `(1 + rho[7])·columns[b] + rho[7]·columns[b + 128]`. Bit `b` of transpose word `j` is bit `j` of partial `b`. `tau` is `sum_j alpha^j·transpose[j]`. |
| `bridge` | Evaluate the bridge weight of `r` and `q` at `alpha`. The `conjugate` case sets `alpha` to the field element with raw word 2, squared 37 times. |

The generator checks the final code, closing, partials, transpose evaluation and bridge weights
against direct sums. In a `bridge` case, `r` and `q` have the same length `m`, and the direct sum is
`sum_z eq(q, z)·phi(eq(r, z))`. Here `z` ranges over the `2^m` indices of the Boolean cube,
`eq(p, z)` is the product over `l` of `p[l]` when bit `l` of `z` is set and `1 + p[l]` otherwise,
and `phi(t)` adds `alpha^h` for each set bit `h` of the raw word of `t`. The generator cannot call the
verifier's crate-private query-weight and final-code functions. For query weights it calls
`crates/binary-jolt-verifier/src/whir/sample.rs::sample_weight` at the point of each position. It
takes the powers from `crates/binary-jolt-verifier/src/whir/challenge.rs::ClaimCoefficients`, and
it computes the closing evaluation with scalar leaf folds. For final code it compares
`crates/binary-jolt-verifier/src/whir/sample.rs::sample_value` with products of
`crates/binary-jolt-verifier/src/whir/code.rs::DomainTable::w_hat` and, when `d` is at most 8,
with `crates/binary-jolt-verifier/src/whir/code.rs::encode_by_definition`.

Treat `sample/34`, `fold_leaf/wrong_lanes` and the failing `overflow` and `final_code` cases as
Rust-only guards. `crates/binary-jolt-verifier/src/whir/code.rs::DomainTable::new` checks that
`c <= d <= 32` and receives no message. The `test-utils` encoder `encode_by_definition` checks the
same dimensions and that the message has `2^c` entries per lane. The generator calls the encoder
with one lane and only when `d` is at most 8, which covers the `short` case. For `d` at most 8, the
generator also looks up each position in the full codeword and reports `FinalCodeMismatch` for a
position outside it, which reproduces the `[2, 8]` case in the test of the crate-private evaluator.
For `d` above 8, the generator has no explicit message-length or position guard. The verifier's
final-code guard tests are
`crates/binary-jolt-verifier/src/whir/code/tests.rs::code_dimensions_reject_typed_faults` and
`crates/binary-jolt-verifier/src/whir/code/tests.rs::final_code_evaluation_literal_and_shape`.

### Tree

`positions` draws query positions for a level with `2^d` positions. Each entry of `draws` is a
field element whose raw word holds four 32-bit query words, with word `i` in bits `32i` through
`32i + 31`. Take the first `count` words in draw order, keep the low `d` bits of each, then sort
the results and remove duplicates. A `null` count opens every position from 0 to `2^d - 1` and
uses no draws.

`hash` hashes, under `suite`, the `length` bytes that start at byte `offset` of `bytes`. In the
64-byte cases, the generator also checks that this digest equals the node hash with the first 32
bytes as the left child and the last 32 bytes as the right child.

`multiproof` authenticates leaves against `root` in a tree of depth `depth`. Decode `leaves` into
consecutive chunks of `width` bytes and keep every chunk, even when the number of chunks differs
from the number of positions. Pass every entry of `siblings` to the verifier. A valid proof has one
chunk per position, with chunk `i` the leaf at `positions[i]`, and the verifier consumes every
sibling, bottom layer first and, within a layer, left to right. The `count` cases supply two
chunks for one position, and the `extra` cases supply one sibling more than the verifier consumes.
`leaf_bytes` is the leaf width that the verifier expects, which differs from `width` only in the
`width` cases. Every case passes WHIR level number `level` (2) to the verifier, but only
`CountMismatch` and `MerkleAuthentication` errors record it. The `width` cases fail with `Shape` on
`Leaves`, which has no level.

The `repeated` and `outside` cases fail Rust's position checks. If a reader skipped those checks,
the frontier would end with two entries, and a reader that requires exactly one final entry would
still reject both cases. Test the Lean position check separately, or assert that the rejection
happens before the frontier walk.

### Wire and preamble

`trace_set` asks whether `set` is a parameter set that a native statement may configure, that is,
a set with the trace role (`crates/binary-jolt-verifier/src/whir/params.rs::ParameterSet::trace`).

`commitment` and `opening` decode standalone section bytes. A successful `commitment` returns the
parameter set id `set`, the `root` digest and the `samples`, and a successful `opening` returns
`null`. Re-encoding a successful decode must reproduce `bytes` exactly. The standalone opening
includes little-endian `u32` leaf and digest counts. Both codecs use an eight-byte little-endian
word at each enabled nonce site.

`frame` runs the registered verifier on the whole proof. The proof format has no outer commitment
or opening length prefixes. A frame failure records one debug string in `error`. For
`ProofDecode(cause)` it records the debug output of `cause`, such as
`Format(WrongEpoch { expected: 1, received: 3 })`. Otherwise it records the whole verifier error.

An edit case's input holds `base`, `at`, `remove`, `insert` and `zeros`. It takes every other
input from the case named `base` with the same `op`. To build its bytes, replace the `remove`
bytes at offset `at` with the hex-decoded `insert`, followed by `zeros` zero bytes. Apply the edit
to `prefix` concatenated with `bytes` for `stream`, and to `bytes` alone for the other operations.
Each edit starts from the base bytes, not from another edit's result.

A `typed` case starts from the `opening` case named `base`, and its input takes one of two forms.
With `mutation`, the case decodes the base opening, applies the named change, and expects the
opening's shape check against the schedule to reject the result. With `retained_samples` instead,
the case leaves the opening unchanged and checks a commitment state that retains that many samples
against the exact schedule (last table row). The level-local mutations `form`, `width`,
`final_values`, `overflow` and `positions` change level 0, and round 0 where a round applies.
`bridge` and `closing` remove nonces that belong to the whole opening, and `batch` and
`fold_and_batch` change level 1. `form`, `width`, `final_values`, `bridge`, `closing` and
`retained_samples` use the one-level `exact` base. `batch`, `fold_and_batch`, `positions` and
`overflow` use the multi-level `sampled` base.

| Mutation | Change |
| --- | --- |
| `form` | Replace the scalar round with four zero affine fields. |
| `width` | Keep the leaf count and use 16 zero bytes per leaf. |
| `final_values`, `overflow` | Remove the last entry of the final message's values (`final_values`) or of the overflow array (`overflow`). |
| `bridge`, `closing`, `positions` | `bridge` removes the bridge nonce, and Rust reports level 0, round 0. `closing` removes closing nonce 0, and Rust reports round 0 at a level equal to the number of levels (1 for the one-level `exact` base). `positions` removes the position nonce of level 0. |
| `batch`, `fold_and_batch` | Remove the batch nonce at level 1. `fold_and_batch` also removes fold nonce 0 at level 1. |
| `retained_samples` | The input holds `retained_samples` (2) in place of `mutation`, and the opening stays unchanged. Rust verifies a commitment with two zero samples under the schedule with a synthetic Johnson level 0 at the same geometry. It then verifies the `exact` opening against the resulting state. The opening passes its shape check, and `crates/binary-jolt-verifier/src/whir/verify/body.rs::OpeningBody::new` then rejects the state with `Shape` on `CommitSamples`, because the exact schedule expects no retained samples. Replaying only the opening shape check cannot produce this rejection. |

For `preamble` and the `frame` base case `registered`, look up `program` by `name` in the
`fixtures.programs` array of `BinaryJoltQed/fixtures/initialized.json`. Use its public RV64I
program, statement and header at `log_rows`. Select the WHIR row for `suite` and `set`, whose
digest is `registration`. `frame` cases use suite 1 only. A `preamble` result holds the session id
(`session_id`), the total initialization byte count (`initialization_bytes`) and the duplex state
immediately before commitment (`state`, with its 25 `lanes`, `absorb_pos` and `squeeze_pos`). The
generator obtains these from `crates/binary-jolt-verifier/src/transcript.rs::preamble` and
`crates/binary-jolt-verifier/src/transcript/session.rs::Identity::session_id`.

### Production execution stream

Each successful `stream` case in `stream.json` uses the public RV64I counting loop from
`crates/binary-jolt-prover/src/test_programs.rs::program_fixture_in`. Use the program and
statement from `initialized.json` and the header in the proof itself. The single sheet makes
`log_rows` the trace exponent. Admit the encoded `descriptor` and check its digest against
`registration`. The two `reference_*` cases use experimental set 1 and match the two saved
preambles. The `exact` and `sampled` cases use release set 5 with Keccak-256 and SHA3-256,
respectively.

`input.prefix` holds the proof up to the main opening. `input.bytes` holds exactly the opening,
which ends the proof. Concatenate them for whole-proof verification. All offsets are absolute
from the first proof byte. A successful verification records these fields in `rust.value`.

| Field | Meaning |
| --- | --- |
| `preamble`, `byte_bound` | The pre-commitment result described above and the admitted maximum proof size in bytes. |
| `commitment` | `offset` and `length` of the markerless root and scheduled samples in `prefix`. |
| `offset`, `length` | Start and byte length of the opening. Subtract this offset to address `input.bytes` alone. |
| `messages` | Ordered reads with `kind`, `level`, `offset` and `length`, including zero-length reads. |

The verifier consumes `bridge`, then each level's optional `batch`, `fold` rounds, intermediate
`root`, `overflow` and `samples` or terminal `final_values` and `overflow`, then `positions`,
`rows` and `siblings`. The `closing` rounds use the level after the last committed level.
`bits` gives the grinding difficulty, with `null` for a disabled site. A round includes
`round` (zero-based index) and spans its `count` coefficients plus the enabled nonce at the end.
The other nonce sites occupy only the nonce word when enabled.

`count` counts fields in vectors, rows in `rows` and digests in `siblings`. The `rows` read
also records the byte `width` per row and the verifier's sorted distinct `positions`. The
generator checks the replay against the verifier's read offsets and authenticated hint bytes.
There is no opening tag or encoded hint count. For the exact proofs an extra byte exceeds
`byte_bound` and fails with `Length` at zero. The sampled proof has room under the bound and
fails with `TrailingBytes` at the end of the opening. Truncation inside a protected round reports
its start for short coefficients and the nonce start for a short nonce.

`stream_count` tests the reader directly. Start a cursor at `offset` on the remaining bytes of
the named `stream` base. For `kind` equal to `rows`, call
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::rows` with `count` and `width`.
For `siblings`, call `crates/binary-jolt-verifier/src/proof/stream.rs::Stream::siblings`
with `count` (fixed width 32). The first count beyond the remaining bytes gives `Truncated`.
The first count whose byte size overflows a 64-bit word gives `Length`. Both leave the cursor
at the recorded offset.

### WHIR rejection corpus

`generator/src/whir/rejection.rs::vectors` runs the public RV64I `separating` program with the
release descriptor for set 5. Case A covers both suites at `log_rows` 11 and 12. Case B covers
SHA3-256 at 15, with two Johnson levels. The three files share mutation IDs. The two inventories
contain one row per mutation and omit the accepted bases.

| File | Contents |
| --- | --- |
| `rejections.json` | Accepted proofs, standalone openings, mutation inputs and ordered verifier dumps |
| `reasons.json` | `input.expected` gives the predicted fields. `rust.observed` gives Rust's stable `name`, error variant and available coordinates. `rust.matched` compares every predicted field. |
| `sites.json` | `input.base` names the whole proof. `rust.check` identifies the Rust `symbol` relative to `crates/binary-jolt-verifier/src/`, its `branch` and applicable `batch`, `part`, `phase`, `level` and `round`. `rust.covered` requires the predicted failure and evidence for the branch. |

**Bases.** An `honest` case supplies `program`, `suite`, `set`, `log_rows`, the encoded
`descriptor`, its digest `registration`, the proof `header` and the absolute opening offset
`opening`. Start with `header` and append the following bytes in dump order to recover the
execution proof. Include each absorb's `value.bytes` when `value.tag` is null, plus the raw
`value` of each `whir.leaves` and `whir.siblings` entry. This includes each nonce once.

Under `inputs`, `bits` holds the committed rows as four little-endian words per row,
`rows` the public bytecode columns, `initial_ram` the initialized RAM, `io_mask` the two mask
bounds, `val_io` the indexed I/O words and `input_ram` the input words.

For `standalone`, use only the `open` stage of the proof named by `input.base`. Apply the same
byte rule and insert a little-endian u32 before each row block and digest block, including
empty blocks. Divide the block length in bytes by `input.leaf_bytes[index]` for rows or 32
for digests to obtain the count. Use the whole proof's commitment, column claims, trace points
and transcript prefix. The generator requires the counted and execution openings to give the same honest dump.

**Replay.** For a mutation, take `input.wire.base`'s bytes, replace `remove` bytes at `at`
with `insert` followed by `zeros` zero bytes. Offsets start at the beginning of that base.
The whole proof named by `input.base` owns two dictionaries. Wherever `insert` or a replacement
hint value is an object with `blocks`, concatenate the hex strings at those indices in the
whole proof's `input.blocks`, in order. A numeric replacement opening `point` indexes its
`input.points`. All indices start at zero.

An honest `rust.value` is an ordered array keyed by `(stage, name, index)`. The index counts
occurrences within that stage and name. For a rejection, keep the first `rust.value.length`
entries of the honest dump, then substitute the entries in `rust.value.replace` by key.
Reject duplicate keys, replacements outside that prefix and any missing, extra or reordered
entry in the replay. A decoder failure has length zero.

* `session` and `instance` initialize the transcript. Absorbs carry `bytes` and an optional
  `tag`. Each `pow` records `bits` and `nonce`. A priced grind also records the `nonce` absorb
  and `squeeze` bytes. Each `draw` records the field vector in transcript order.
* Native stages record member `claim.input` and `claim.output`, `claim.final`, `claim.expected`,
  `point`, named challenges and each `opening` with its `id`, `value` and `point`. The
  `reduce.cycles` claims and `trace.column` and `trace.row` give the opening request.
* The `whir.*` entries include the messages, `alpha`, `gamma`, `lambda`, `level0`, `batched`,
  each `fold` challenge, sorted `positions`, raw `leaves` and `siblings`, corrected `folded`
  values, each `closing.challenge` and both sides of `closing`. Folds use a continuous
  repeat index across levels. The target round resets at each level.

**Mutations.** For absorbed messages, `stage`, `name`, `index`, `byte` and `xor` identify the
single change in the proof and prover transcript. `target` gives its protocol coordinates.
Later bytes include the honest continuation. Hint edits change proof bytes only. A shift rotates
the block left by one row or digest. A failing grind records the in-range `nonce`, `bits`,
wire offset and computed `check` bytes. Only standalone openings have count mutations. Each
changes a count and resizes its payload, preserving the suffix. The scanner rejects impossible
counts and out-of-range nonces as `Scheme`. Admissible wrong counts reach the Merkle check.
The generator compares the borrowed reader's verdict with the decoded opening recorded through
`crates/binary-jolt-verifier/src/test_utils/dump.rs::opening_dump`.

The observed reason can include the stage, position, expected and actual values, or a wire
cause and byte offset. For `router.slots`, `upstream_stage` identifies the stage in
`StageClaimOutputMismatch`. Before verifying a final code mutation, the generator takes the fold
challenges from the honest prover and the query draws from its continuation after the edit.
It folds the serialized rows by direct lane weights and compares them with the encoding of
the final message plus overflow. A constant edit changes every position. An edit to overflow
coefficient zero changes exactly the positions at or above `2^c`. The verifier's recorded folds
supply the observed operands.

Decoder branches use the changed field and its unchanged prefix to distinguish identical
errors. Typed shape guards remain in `wire.json`. The admitted schedule
fixes round forms, widths and nonce presence, and the execution reader derives hint counts from
sorted distinct positions. Lean-only guards have no Rust site. Generation retains an unexpected
failure or stopped prover as uncovered. For each run, `--check` derives the required mutation
targets and source checks from the native phase table and WHIR schedule. Every pair must occur
exactly once. The check also rejects uncovered cases, unclassified sites, missing WHIR reasons
from the Rust inventory and any byte drift.
