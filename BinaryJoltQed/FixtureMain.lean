import BinaryJoltQed.Tests.Exec.Fetched

/-!
# Compiled fixture checks

The `test-fixtures` executable exits with an error on a malformed fixture or a mismatch.

## Main definitions

* `main` runs the checks from `Tests/Exec/Fetched.lean`.
-/

open BinaryJoltQed.Tests.Verifier.Fixtures BinaryJoltQed.Tests.Exec.Fetched

/-- Fail on the first mismatch with the Rust fixtures. -/
def main : IO Unit := do
  -- keep: (d) Rust's trace tables fetch the entry and final PC, the fetched, weighted and claim
  -- openings agree with them at Boolean points, and the static openings are Rust's packed rows
  fixtureCheck check
