# Executable verification of public RV64I proofs

[`Verifier.verify`](../BinaryJoltQed/Verifier/Chain/Defs/Run.lean) accepts a statement
and proof bytes. It checks a single execution of a public RV64I program with one
sheet, no advice and no extension records. The test commitment reveals the table.
Because it reads the epoch-5 proof format, it rejects the format prefix of an
epoch-1 proof from the Rust prover (see the [format caveat](trust.md#the-main-caveats)).
It is separate from the [interactive proof with ideal oracles](reader-path.md).

Read [`Chain.verify_sound`](../BinaryJoltQed/Verifier/Chain.lean) from the premise
`verify s proof = .ok ()`. Acceptance implies successful header and body decoding,
admission, seven successful batch replays at the challenges from one duplex sponge,
completion of the vector schedule and a transparent opening check. A replay runs
the batch with the recorded challenges. The verifier uses a duplex sponge to absorb
messages and generate those challenges in order.

* Follow the [decoder and transcript](executable-layer/verifier.md) to compare the
  order of checks with Rust.
* Inspect the [final reduction](executable-layer/stages/reduce-cycles.md) to see
  which individual column values would still need authentication.
* Run the [fixture checks](executable-layer/validation.md) to compare selected
  Rust proofs, mutations and transcript values.

The [WHIR stream proofs](../BinaryJoltQed/Verifier/Commitment/Whir/Stream.lean)
describe a different opening format. Inspect `readOpeningStream_ok` and
`readOpeningStream_error_iff` for the layout and position assumptions. They identify
the bytes consumed by a successful read and the first failure on a rejected read.
These results do not replace the transparent opening in `Chain.verify_sound`.
The [trust review](trust.md) lists the limits of both results.
