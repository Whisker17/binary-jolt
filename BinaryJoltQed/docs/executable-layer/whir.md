# The WHIR opening walk

The [opening verifier](../../BinaryJoltQed/Verifier/Commitment/Whir/Defs/Run.lean)
checks a public, single-sheet RV64I opening in epoch 1. It can replay a decoded
proof or read the execution stream as it draws challenges. Both paths use the
same fold, authentication and closing checks. The
[executable RV64I verifier](../executable-layer.md) still uses a transparent opening.

All 25 WHIR correspondence theorems are proved. In the
[proof modules](../../BinaryJoltQed/Verifier/Commitment/Whir/Proofs/),
`Checks.lean` and `Commit.lean` cover validation and commitment,
`Walk.lean` and `Typed.lean` cover typed replay and acceptance, and
`Layout.lean` relates reads to transcript events. `Bounds.lean` and `Shapes.lean`
derive the bounds and wire shapes of accepted openings.
[Sound.lean](../../BinaryJoltQed/Verifier/Commitment/Whir/Sound.lean) uses
`OrderedWalk.lean`, `Outcomes.lean`, `Prefix.lean` and `Rejected.lean` to prove
that the streaming walk agrees with the typed walk on success and to identify
the completed reads and observed events on failure.

## Inputs and check order

The commit program looks up the schedule, absorbs the root and pairs each
sample point with its claimed value. It retains the schedule, parameter set,
geometry, hash suite, root and sample pairs in `State`.

* `opening state request typed` takes a `TypedOpening`. Its `proof` field is an
  `Opening`, and `scalar` ensures that every closing round is a scalar pair, as
  in Rust. The verifier checks the retained geometry, the proof's parameter set,
  the entire proof shape, the retained sample count and the level dimensions.
* `(openingStream state request).run cursor` starts at the opening's absolute
  byte offset. Before reading any bytes, the verifier checks the retained
  geometry, sample count and level dimensions. The stream carries no parameter
  set or hint counts. On a geometry mismatch, the expected exponent comes from
  the schedule on this path and from the retained geometry on the typed path.

Both paths [check the request](../../BinaryJoltQed/Verifier/Commitment/Whir/Defs/Check.lean)
against the retained geometry. The verifier requires a row exponent from 1 to
32, eight column coordinates, one row coordinate per row variable and 256
column values, in that order. It folds the columns into 128 partials at the
last column coordinate. It retrieves that coordinate again and checks the
exponent and row length on the derived claim before the bridge nonce.

At a Johnson level the verifier checks the position proof of work, rejects
zero queries with `Shape{Leaves, 1, 0}`, then draws, sorts and deduplicates the
positions. At an exact level it opens every position without a draw.

## Typed replay and acceptance

A [scheme adapter](../../BinaryJoltQed/Verifier/Commitment/Interface.lean)
can use the following fields to discard the diagnostic result of a typed run.

```lean
OpeningProof := Whir.TypedOpening
verifyOpening _ state request typed := do
  let _ ← Whir.opening state request typed
  pure ()
```

The opening theorems require `state.WellFormed` on both paths.
`commit_sound` supplies this premise after a successful commit replay.
It includes agreement with the public schedule lookup, schedule validity,
matching geometry and the sample count. Neither opening path repeats the
lookup. Both transcript-error theorems need the premise. For example, at
difficulty 58 the duplex rejects nonce zero with `grindShape` before checking
the proof of work. Valid schedules exclude that difficulty.

For `typed : TypedOpening` and `hState : state.WellFormed`, the typed
statements relate the program to the underlying proof as follows.

| Statement | Result |
| --- | --- |
| `opening_sound hState hRun` | Successful replay consumes `drawn.flatten` for some `drawn : Draws`. It requires `Accepts state request typed.proof drawn` and returns `openedOf state request typed.proof drawn`. |
| `opening_iff hState` | A duplex run succeeds exactly when those draws, acceptance and output agree and `Follows start (openingEvents state.schedule typed.proof drawn) finish` holds. |
| `opening_trace hState hRun hShaped hDraws` | For shaped draws matching the run, `observed (opening state request typed) start` equals `openingEvents state.schedule typed.proof drawn`. |

## Stream reads and failures

On success, `openingStream_sound` specifies the same output and events and
the exact bytes consumed by the verifier. The caller checks for trailing bytes.
On failure, `ExecutionPrefix` relates the completed reads to the input bytes,
draws and attempted events. `Opening.StreamShaped` fixes one leaf per distinct
position and exactly the missing sibling digests. Neither read emits an event,
so the event list alone cannot distinguish their boundaries.

| Failure | Last completed read or next attempted operation |
| --- | --- |
| Request check | No opening bytes have been read. |
| Wire error | Rust reports the start of the read. If a protected round has complete coefficients and a truncated or malformed nonce, Rust reports the start of the nonce. |
| Proof of work | The last read ends with the rejected nonce. The last active site determines the phase, level and round. |
| Merkle authentication | The verifier has read all siblings of the failing level. |
| Final code | The verifier has read the last level's siblings. |
| Closing identity | The verifier has read the entire opening. |

## Fixture coverage

The [walk test](../../Tests/Verifier/Whir/WalkCases.lean) runs commit and both
opening paths on four [accepted streams](../../fixtures/whir/stream.json) and
five honest proofs from the [rejection corpus](../../fixtures/whir/rejections.json).
For the streams, it checks the preamble against Rust, replays the seven native
batches and draws the column point to recover the request. It compares the
positions and final offset with Rust and checks that both paths agree on the
results, draws, events and final duplex state.

The corpus includes Rust's transcript. The test compares the retained
commitment and sample pairs, the duplex state after commit and the events
of both phases against that record. It compares each draw as one event and
checks the nonce absorb and squeeze bytes even when the proof of work fails.

For an edited execution proof, the test checks the streaming walk's first
failure. For a counted opening, it checks the standalone decoder first and
runs the typed walk only if decoding succeeds. It counts 522 earlier header
or native-stage failures from the Rust records without running either walk.

In `A_12_1`, changing a leaf or a sibling gives the same authentication error
and events. The test cuts both proofs around the hint boundaries. The 205
leaves start at byte 14824, the 199 siblings start at 119784, and authentication
can fail only after the verifier reaches 126152.
