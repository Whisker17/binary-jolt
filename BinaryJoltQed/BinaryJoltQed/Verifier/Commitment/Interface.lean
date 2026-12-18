import BinaryJoltQed.Verifier.Transcript.Program

/-!
# The bit-table commitment interface

A commitment scheme for the committed bit table is two transcript programs, placed where Rust's
verifier places them (`BitsCommitmentScheme::verify_commit` and `verify_opening`,
`crates/binary-jolt-verifier/src/commitment.rs::BitsCommitmentScheme`). This module gives
`BitsGeometry`, `TraceOpening` (only `Public`), the opening request `BitsOpening`, and
`BitsScheme` with the transcript programs `verifyCommit` and `verifyOpening`. `FS.mapError`
(`Transcript/Program.lean`) relabels a program's errors, so that a verifier whose errors wrap the
scheme's can run these programs. The two programs run here:

- `verifyCommit setup geometry opening commitment` runs after the preamble and before any
  front-end challenge
  (`crates/binary-jolt-verifier/src/verifier/commitments.rs::bind_trace`, which runs the preamble
  before `verify_commit`), absorbs the scheme's commitment messages and returns the retained
  state;
- `verifyOpening setup state opening proof` runs at the end, after the late opening sequence has
  absorbed the column values, one append per column
  (`crates/binary-jolt-verifier/src/stages/hosted.rs::append_outputs`), and drawn
  the `LOG_SHEET_COLUMNS` column coordinates (`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream`). A
  sheet has 256 columns, so there are eight coordinates (`SHEET_COLUMNS` and `LOG_SHEET_COLUMNS`,
  `crates/binary-jolt-arith/src/layout.rs::SHEET_COLUMNS`,
  `crates/binary-jolt-arith/src/layout.rs::LOG_SHEET_COLUMNS`). Rust builds the opening request from
  these values (`crates/binary-jolt-verifier/src/verifier/openings.rs::request`) and passes it to
  `crates/binary-jolt-verifier/src/commitment.rs::BitsCommitmentScheme::verify_trace_stream`, which checks the claimed column values against
  the committed table under the scheme's own opening relation. That relation need not fix each
  value: the transparent scheme (`Commitment/Transparent.lean`) checks only the 128 partials folded
  at the last column coordinate
  (`crates/binary-jolt-prover/src/commitment/transparent.rs::TransparentCore::verify_opening`), so
  two wrong values can cancel in a pair.

`docs/executable-layer/verifier.md` calls the two programs `commit` and `open`; the fields carry
Rust's names, since `open` is a Lean keyword.

The interface covers the public-program, single-sheet path. `TraceOpening` uses Rust's
`Public` variant and the opening has no static faces
(`OpeningRequest::statics`, `commitment.rs::OpeningRequest`, is `None`:
`crates/binary-jolt-verifier/src/verifier/openings.rs::request` builds it with `StaticOpening::of_faces`,
which returns `None` when no face is present, `commitment.rs::of_faces`).
-/

namespace BinaryJoltQed.Verifier

open Transcript

/-- The geometry of the committed bit table: 256 columns and `2^logRows` rows (`BitsGeometry`,
`crates/binary-jolt-verifier/src/commitment.rs::BitsGeometry`; `SHEET_COLUMNS`,
`crates/binary-jolt-arith/src/layout.rs::SHEET_COLUMNS`). The front end admits `1 ≤ logRows ≤ 32`
(`BitsGeometry::validate`, `commitment.rs::validate`); a scheme may bound it further. -/
structure BitsGeometry where
  /-- `log_rows`, the row exponent. -/
  logRows : Nat
  deriving DecidableEq, Repr

/-- The opening a trace commitment serves (`TraceOpening`,
`crates/binary-jolt-verifier/src/whir/params.rs::TraceOpening`). Only `Public` is reachable on the
admitted path; Rust's `Committed` and `Terminal` variants serve committed programs. -/
inductive TraceOpening where
  /-- `TraceOpening::Public`. -/
  | publicTrace
  deriving DecidableEq, Repr

/-- The opening request of the committed table (`BitsOpening`,
`crates/binary-jolt-verifier/src/commitment.rs::BitsOpening`): the 256 claimed column values at the
row point, and the eight column coordinates drawn after the values are absorbed. Points are low
variable first. A scheme checks the three lengths. -/
structure BitsOpening where
  /-- The geometry authenticated during the commit phase. -/
  geometry : BitsGeometry
  /-- The eight column coordinates $\rho$. -/
  columnPoint : Array F128
  /-- The `logRows` row coordinates of the final reduction batch. -/
  rowPoint : Array F128
  /-- The 256 claimed column values at `rowPoint`, in column order. -/
  columns : Array F128

/-- A bit-table commitment scheme on the admitted path: its setup, wire types, retained state
and error type, and the two transcript programs (`BitsCommitmentScheme`,
`crates/binary-jolt-verifier/src/commitment.rs::BitsCommitmentScheme`, its types at
`commitment.rs::BitsCommitmentScheme` and the programs at `commitment.rs::BitsCommitmentScheme`). -/
structure BitsScheme where
  /-- `VerifierSetup`. -/
  Setup : Type
  /-- `Commitment`, the decoded commit-phase messages. -/
  Commitment : Type
  /-- `VerifierState`, retained from the commit phase to the opening. -/
  State : Type
  /-- `OpeningProof`, the decoded opening evidence. -/
  OpeningProof : Type
  /-- `Error`, the scheme's rejections. -/
  Error : Type
  /-- `verify_commit`: check the geometry and absorb the commitment messages. -/
  verifyCommit : Setup → BitsGeometry → TraceOpening → Commitment → FS Error State
  /-- `verify_opening`: consume the retained state and check the opening. -/
  verifyOpening : Setup → State → BitsOpening → OpeningProof → FS Error Unit

end BinaryJoltQed.Verifier
