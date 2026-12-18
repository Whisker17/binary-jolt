import BinaryJoltQed.Exec.Defs.Routers
import BinaryJoltQed.Tests.Verifier.RouteWeights

/-!
# Runtime route weights against Rust

Two fixture checks on each of the eleven layouts of `fixtures/route_weights.json` (read by
`Tests/Verifier/RouteWeights.lean`), at Rust's seeded short point $x$, row point $\rho_1$ and
lane coefficients, with $\theta = X$. Each check fails with the names of the mismatching
layouts or with the reader's error, and the `test-route-fixtures` executable
(`RouteFixtureMain.lean`) runs both. `Exec.routeWeight` over `Routes.canonical` of the
recorded chunk widths and lowest address gives Rust's `RouterShortLane::route_weight`
(`crates/binary-jolt-verifier/src/stages/router/slots/lane.rs::route_weight`) for each of the
five routers; this is the call that `routeWeight_canonical` (`Exec/Routers.lean`) proves equal to
`EvalContext.routeWeight`. `Exec.columnWeights` gives the first 448 of Rust's
`LaneWeights::columns` (`crates/binary-jolt-verifier/src/public/routes/lane.rs::columns`), and
Rust's remaining 64 padded columns are zero, which is the value `getD` reads past the runtime
array. Of the fixtures it depends only on `route_weights.json` (the `RouteWeightTests` library of `lakefile.toml`), so an edit to another
fixture does not rebuild it.
-/

namespace BinaryJoltQed.Tests.Exec.RouteWeights

open BinaryJoltQed BinaryJoltQed.Exec BinaryJoltQed.Protocol BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Tests.Verifier.Fixtures BinaryJoltQed.Tests.Verifier.RouteWeights

/-- The points of one record: $x$, $\rho_1$, the lane coefficients and $\theta = X$; the fields
the route weight does not read are empty or zero. -/
def pointsOf (r : Record) : Points F128 where
  θ := BF128Ghash.ofBitVec 0x2#128
  τ := #[]
  ρ₁ := r.rho1.toArray
  r₁ := #[]
  x := r.x.toArray
  r₃ := #[]
  τOut := #[]
  aRam := #[]
  r₄ := #[]
  r₅ := #[]
  aBc := #[]
  r₆ := #[]
  laneA := r.laneA
  laneB := r.laneB
  γRead := fun _ => 0
  γProtect := 0
  γRamVal := fun _ => 0
  γBc := fun _ => 0
  γRamRa := fun _ => 0
  δ := fun _ => 0
  μ := #[]

/-- The routers in `Router::index` order, the order of `Record.weights`. -/
def routers : List Router := [.variant, .shift, .memory, .compare, .branch]

/-- The runtime route weight of each router at one record, over the canonical entries of the
recorded layout. -/
def weightsOf (r : Record) : List F128 :=
  routers.map fun rt =>
    routeWeight (pointsOf r) rt (Routes.canonical ⟨r.widths, r.lowestAddress.toNat⟩ rt.toLane)

/-- Fail with the names of the records whose runtime route weights differ from Rust's, or with
the reader's error. -/
def checkWeights : Except String Unit := do
  let bad := (← records).toList.filter (fun r => weightsOf r != r.weights.toList) |>.map (·.name)
  unless bad.isEmpty do throw s!"the runtime route weights differ from Rust's on {bad}"

/-- Fail with the names of the records whose runtime column weights differ from Rust's, or with
the reader's error: the 448 witness columns must agree and Rust's 64 padded columns must be
zero. -/
def checkColumns : Except String Unit := do
  let bad := (← records).toList.filter (fun r =>
    columnWeights (pointsOf r) != r.columns.extract 0 448 ||
      (r.columns.extract 448 512).any (· != 0)) |>.map (·.name)
  unless bad.isEmpty do throw s!"the runtime column weights differ from Rust's on {bad}"

end BinaryJoltQed.Tests.Exec.RouteWeights
