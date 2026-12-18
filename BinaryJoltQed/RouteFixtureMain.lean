import BinaryJoltQed.Tests.Exec.RouteWeights

/-!
# Compiled router fixture checks

The `test-route-fixtures` executable exits with an error on a malformed fixture or a mismatch.

## Main definitions

* `main` runs the checks from `Tests/Exec/RouteWeights.lean`.
-/

open BinaryJoltQed.Tests.Verifier.Fixtures BinaryJoltQed.Tests.Exec.RouteWeights

/-- Fail on the first mismatch with the Rust fixtures. -/
def main : IO Unit := do
  -- keep: (c) the runtime route weights of all five routers against Rust's `route_weight` on
  -- all eleven layouts; mutation: dropping the idle factor `1 + x_i` in `routeWeight` fails it.
  fixtureCheck checkWeights

  -- keep: (c) the runtime column weights against Rust's `LaneWeights::columns`; mutation:
  -- swapping `laneA` and `laneB` in `columnWeight` fails it.
  fixtureCheck checkColumns
