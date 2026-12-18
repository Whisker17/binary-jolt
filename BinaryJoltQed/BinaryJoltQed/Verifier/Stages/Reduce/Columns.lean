import BinaryJoltQed.Verifier.Stages.Configured

/-!
# The column reduction of a trace with growth sheets

The trace table normally has one sheet of 256 columns, and the verifier draws the eight column
coordinates of the opening point directly. When an instruction family's records do not fit, the
committed table grows extra sheets (`Dims.logCommittedSheets`). The prover then runs one more
Sum-check over the column and sheet variables, whose final point replaces the directly drawn
column coordinates, and sends 128 partial sums for the opening. These messages follow the final
cycle reduction and precede the opening.

## Main definitions

* `Columns.Message`: the Sum-check rounds and the 128 partial sums.

## Main results

This module states no theorems.
-/

namespace BinaryJoltQed.Verifier.Stages.Reduce.Columns

open Transcript

/-- The messages of the column reduction: Sum-check rounds over the eight column variables and
the sheet variables, then the 128 partial sums of the column values that the opening checks.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::ColumnsProof` -/
structure Message where
  /-- The Sum-check rounds, a placeholder whose shape Lean does not fix yet: Rust sends eight
  plus `Dims.logCommittedSheets` rounds of degree two
  (`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::round_count`,
  `crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::COLUMNS_DEGREE`). Rust field
  `rounds`. -/
  rounds : UnshapedRounds
  /-- The 128 partial sums, half the number of columns of a sheet. Rust field `partials`
  (`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::PARTIALS`). -/
  partials : Vector F128 128

end BinaryJoltQed.Verifier.Stages.Reduce.Columns
