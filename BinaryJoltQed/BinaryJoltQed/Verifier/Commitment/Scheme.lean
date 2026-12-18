import BinaryJoltQed.Verifier.Dims

/-!
# Commitment schemes as types of proof messages

A decoded proof holds two messages of the commitment scheme for the committed trace table. The
prover sends the commitment after the statement and the proof header, before the protocol's
first Sum-check. It sends the opening proof after the last claim about the table.

This module gives a scheme as its two message types, each a function of the proof dimensions.
It also gives the two schemes Rust provides. The transparent scheme opens the whole committed
table. WHIR is the succinct scheme. `Commitment/Whir/Defs/Messages.lean` defines the WHIR
messages, and `Commitment/Whir/Spec/Accepts.lean` states WHIR acceptance. This module does not
use them yet: `whirScheme` keeps placeholder types, and a later module connects the two.

The interface indexes both message types by the proof dimensions. The transparent scheme uses
the committed row exponent `Dims.logCommittedRows`. This exponent counts the growth sheets of
the table as well as the trace cycles. The WHIR placeholder types ignore the dimensions.

`BitsScheme` (`Commitment/Interface.lean`) gives a scheme's transcript programs; this module
gives only the message types that a decoded proof stores.

## Main definitions

* `CommitmentScheme`: the commitment type and the two opening types, as functions of the dimensions.
  One opening type serves a public program and the other a committed program.
* `CommitmentScheme.Opening`: the opening type that the program form selects, with
  `CommitmentScheme.Opening.ofPublic`.
* `transparentScheme`: the transparent scheme.
* `WhirCommitmentPlaceholder`, `WhirOpeningPlaceholder`, `WhirCommittedOpeningPlaceholder` and
  `whirScheme`: WHIR, with placeholder message types.

## Main results

This module states no theorems.

## References

* G. Arnon, A. Chiesa, G. Fenzi and E. Yogev, *WHIR: Reed–Solomon Proximity Testing with
  Super-Fast Verification*.
-/

namespace BinaryJoltQed.Verifier

/-- A commitment scheme for the committed trace table, given by the types of the messages a
proof holds. The prover sends the commitment after the proof header and the opening proof after
the last claim about the table. A commitment may itself interleave with verifier challenges.
WHIR's verifier absorbs the Merkle root and draws the out-of-domain sample points. It then
absorbs the claimed sample values (`crates/binary-jolt-verifier/src/whir/verify.rs::WhirBits`).
The opening proof takes one of two forms. For a public program it opens the trace table alone.
For a committed program it also opens the committed program in the same proof. Each type is a
function of the proof dimensions, which fix the size of the table through `Dims.logCommittedRows`.
`crates/binary-jolt-verifier/src/commitment.rs::BitsCommitmentScheme` -/
structure CommitmentScheme where
  /-- The decoded commitment messages.
  `crates/binary-jolt-verifier/src/commitment.rs::BitsCommitmentScheme::Commitment` -/
  Commitment : Dims → Type
  /-- The decoded opening proof for a public program.
  `crates/binary-jolt-verifier/src/commitment.rs::BitsCommitmentScheme::OpeningProof` -/
  PublicOpening : Dims → Type
  /-- The decoded opening proof for a committed program, which opens the trace table and the
  committed program together.
  `crates/binary-jolt-verifier/src/commitment.rs::BitsCommitmentScheme::CommittedOpeningProof` -/
  CommittedOpening : Dims → Type

/-- The program form in `dimensions` selects the decoded opening type. A public program
requires the trace opening alone. A committed program also requires the static opening.
Rust checks this choice against the key and the request when it verifies typed evidence
(`crates/binary-jolt-verifier/src/commitment.rs::OpeningInput`,
`crates/binary-jolt-verifier/src/commitment.rs::BitsCommitmentScheme::verify_trace_opening`). -/
def CommitmentScheme.Opening (scheme : CommitmentScheme) (dimensions : Dims) : Type :=
  match dimensions.program with
  | .publicProgram => scheme.PublicOpening dimensions
  | .committedProgram => scheme.CommittedOpening dimensions

/-- An opening proof for a public program, as the opening of `scheme` at dimensions with a
public program. -/
def CommitmentScheme.Opening.ofPublic {scheme : CommitmentScheme} {dimensions : Dims}
    (isPublic : dimensions.program = .publicProgram) (opening : scheme.PublicOpening dimensions) :
    scheme.Opening dimensions :=
  cast (by unfold CommitmentScheme.Opening; rw [isPublic]) opening

-- CHECK: crates/binary-jolt-prover/src/commitment/transparent.rs::TransparentCore::rows
-- applies the 20-bit limit to the transparent table, including every sheet.
/-- The committed table opened in the clear: $2^{\mathrm{logRows}}$ rows of 256 bits, each packed
into 32 bytes. Here `logRows` is the committed row exponent (`Dims.logCommittedRows`). For a table
of one sheet the rows are the trace cycles. The transparent scheme permits at most $2^{20}$ rows.
`crates/binary-jolt-prover/src/commitment/transparent.rs::TransparentOpening`,
`crates/binary-jolt-prover/src/commitment/transparent.rs::TransparentCore` -/
abbrev TransparentTable (logRows : Nat) : Type :=
  {table : Exec.Committed //
    logRows ≤ Transparent.maxLogRows ∧ table.words.size = 32 * 2 ^ logRows}

/-- Placeholder for the part of the transparent scheme's opening that opens a committed program.
Rust's part carries no bytes: the verifier checks the opened faces against the static key it
holds. Lean does not model committed programs yet and does not state that check. A value
records only that the part is present.
`crates/binary-jolt-prover/src/commitment/transparent.rs::TransparentStaticOpening` -/
structure TransparentStaticOpeningPlaceholder where

/-- The transparent commitment scheme, Rust's test scheme. The commitment is a 32-byte SHA3-256
digest. It hashes the row exponent as a little-endian 64-bit word, then the table bytes. The
opening proof is the whole table. The verifier checks the digest and then the claim's 128 folded
column partials. Partial $b$ folds columns $b$ and $b + 128$ by the last column coordinate. Both
opening forms are indexed by the committed row exponent. For a committed program the opening also
opens the committed program.
`crates/binary-jolt-prover/src/commitment/transparent.rs::TransparentBits` -/
def transparentScheme : CommitmentScheme where
  Commitment _ := Vector UInt8 32
  PublicOpening dimensions := TransparentTable dimensions.logCommittedRows
  CommittedOpening dimensions :=
    TransparentTable dimensions.logCommittedRows × TransparentStaticOpeningPlaceholder

/-- Placeholder for the WHIR parameter set, Merkle root and out-of-domain evaluations. For the
trace, the verifier absorbs the root, draws one point per sample and absorbs the evaluation
vector. For advice the verifier binds the encoded identity separately.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirCommitment` -/
structure WhirCommitmentPlaceholder where

/-- Placeholder for a WHIR opening of a trace or advice table. Any bridge nonce precedes the
folding levels. Each level starts with any batching nonce and the fold rounds with their
nonces. Intermediate levels then send the next root, overflow coefficients and sample values,
in that order. The last level sends the final folded values and overflow coefficients. Each
level ends with any query-position nonce and the Merkle multiproof. Closing rounds and their
nonces follow. The schedule determines which nonces occur.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof` -/
structure WhirOpeningPlaceholder where

/-- Placeholder for a WHIR opening proof that opens the trace table and a committed program
together. Rust has two forms: two separate WHIR openings, or one joined opening.
Lean does not model committed-program openings yet, and this scheme does not yet use the WHIR
messages. A value records only that the opening is present.
`crates/binary-jolt-verifier/src/whir/join.rs::CommittedOpeningProof` -/
structure WhirCommittedOpeningPlaceholder where

/-- WHIR, Rust's succinct commitment scheme for the trace table, with placeholder message types.
The placeholders are constant and ignore the dimensions.
`crates/binary-jolt-verifier/src/whir/verify.rs::WhirBits` -/
def whirScheme : CommitmentScheme where
  Commitment _ := WhirCommitmentPlaceholder
  PublicOpening _ := WhirOpeningPlaceholder
  CommittedOpening _ := WhirCommittedOpeningPlaceholder

end BinaryJoltQed.Verifier
