import BinaryJoltQed.Exec.Defs.Routers
import BinaryJoltQed.Tests.Protocol.Routes

/-! # Runtime column weights against Rust

One `#guard` test: `Exec.columnWeights` at the seeded row point and lane coefficients of
`Tests/Protocol/Routes.lean`, with $\theta = X$, gives the sum $\sum_c\gamma^c w(c)$ over the 448
witness columns that Rust's `LaneWeights::column`
(`crates/binary-jolt-verifier/src/public/routes/lane.rs::column`) gives there; the expected value
is the generated one of that file. `Tests/Exec/RouteWeights.lean` checks the route weights and
all column weights against Rust's recorded values. -/

namespace BinaryJoltQed.Tests.Exec.Routers

open BinaryJoltQed BinaryJoltQed.Exec BF128Ghash

/-- Points with the seeded row point and lane coefficients and $\theta = X$; the fields the column
weights do not read are empty or zero. -/
def pts : Points ConcreteBF128Ghash where
  θ := ofBitVec 0x2#128
  τ := #[]
  ρ₁ := Array.ofFn Tests.Protocol.Routes.ρ₁
  r₁ := #[]
  x := #[]
  r₃ := #[]
  τOut := #[]
  aRam := #[]
  r₄ := #[]
  r₅ := #[]
  aBc := #[]
  r₆ := #[]
  laneA := ofBitVec 0x5ce98a591652096ec42cb7c85e166541#128
  laneB := ofBitVec 0x153e0cd673c9d23f985a9eedba40fd5b#128
  γRead := fun _ => 0
  γProtect := 0
  γRamVal := fun _ => 0
  γBc := fun _ => 0
  γRamRa := fun _ => 0
  δ := fun _ => 0
  μ := #[]

/-- $\sum_{c<448}\gamma^c\,w(c)$ for the runtime column weights. -/
def weightSum (γ : ConcreteBF128Ghash) : ConcreteBF128Ghash :=
  let w := columnWeights pts
  ((List.range 448).foldl (fun (acc, p) c => (acc + p * w.getD c 0, p * γ)) (0, 1)).1

-- keep: (c) the runtime column weights against Rust's `LaneWeights::column`
#guard weightSum (ofBitVec 0xff688397639211639e9f7fd70d847ee0#128) ==
  ofBitVec 0x58f95a1f6c6557988c9cdeb9c64f4383#128

end BinaryJoltQed.Tests.Exec.Routers
