import BinaryJoltQed.Tests.Verifier.Fixtures

/-!
# Rust's route weights

`fixtures/route_weights.json` records, at one seeded point per layout, Rust's
`RouterShortLane::route_weight`
(`crates/binary-jolt-verifier/src/stages/router/slots/lane.rs::route_weight`) for each of the five
routers, and `LaneWeights::columns` (`public/routes/lane.rs::columns`) at the same row point and
lane coefficients, under `Configuration::RV64I`. The layouts are the nine samples of
`Tests/Protocol/Samples.lean` at lowest address 0, and `ramPairLayout` and `ramPairFirstLayout` of
`Tests/Protocol/Routes.lean` at lowest address `0x55555550`. The generator builds each with
`Layout::from_admitted_widths` and records the chunk widths of the layout Rust built. This module
embeds the file and reads its records (`records`). It checks that the file parses, failing the build
with the reader's error, and that the reader rejects a dropped column and a dropped layout. The
comparison with Lean is in `Tests/Exec/RouteWeights.lean`, which imports this module.
-/

namespace BinaryJoltQed.Tests.Verifier.RouteWeights

open Lean BinaryJoltQed.Protocol BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Tests.Verifier.Fixtures

/-- `fixtures/route_weights.json`. -/
def text : String := include_str "../../../fixtures/route_weights.json"

/-- One layout's record. -/
structure Record where
  /-- The Lean name of the layout's chunk widths, such as `layout1` or `ramPairLayout`. -/
  name : String
  /-- The lowest RAM address. -/
  lowestAddress : UInt64
  /-- The chunk widths of Rust's layout, least significant first. -/
  widths : Layout.ChunkWidths
  /-- The short point $x$, low variable first. -/
  x : Vector F128 17
  /-- The row point $\rho_1$. -/
  rho1 : Vector F128 6
  /-- The lane coefficients. -/
  laneA : F128
  laneB : F128
  /-- `route_weight` of each router, in `Router::index` order, which is `LaneRouter` order:
  Variant, Shift, Memory, Compare, Branch. -/
  weights : Vector F128 5
  /-- `LaneWeights::columns`, all `2^COLUMN_VARIABLES` of them; the first 448 are the witness
  columns. -/
  columns : Array F128

/-- An array field of field elements. -/
def fields (j : Json) (k : String) : Except String (Array F128) := do
  (← arr j k).mapM fun c => do field (← c.getStr?)

/-- An array field of exactly `n` field elements. -/
def fieldVector (j : Json) (k : String) (n : Nat) : Except String (Vector F128 n) := do
  let xs ← fields j k
  if h : xs.size = n then pure ⟨xs, h⟩ else throw s!"{k} has {xs.size} entries, not {n}"

/-- An array field of chunk widths. -/
def widthList (j : Json) (k : String) : Except String (List Nat) := do
  (← arr j k).toList.mapM (·.getNat?)

/-- The number of column weights, $2^{\mathrm{COLUMN\_VARIABLES}} = 512$
(`LaneWeights::columns`, `crates/binary-jolt-verifier/src/public/routes/lane.rs::columns`). -/
def columnCount : Nat := 512

/-- The record of one layout. -/
def record (j : Json) : Except String Record := do
  let columns ← fields j "columns"
  unless columns.size = columnCount do
    throw s!"{columns.size} column weights, not {columnCount}"
  pure {
    name := ← str j "name"
    lowestAddress := ← word j "lowest_address"
    widths := ⟨← widthList j "ram_widths", ← widthList j "bytecode_widths"⟩
    x := ← fieldVector j "x" 17
    rho1 := ← fieldVector j "rho_1" 6
    laneA := ← field (← str j "lane_a")
    laneB := ← field (← str j "lane_b")
    weights := ← fieldVector j "weights" 5
    columns }

/-- The layout names in the generator's order (`LAYOUTS`,
`BinaryJoltQed/scripts/fixtures/generator/src/routes.rs::LAYOUTS`): the nine samples of
`Tests/Protocol/Samples.lean`, then the two layouts of `Tests/Protocol/Routes.lean` with a RAM chunk
of width 2. -/
def names : List String :=
  (List.range 9).map (s!"layout{· + 1}") ++ ["ramPairLayout", "ramPairFirstLayout"]

/-- The records of a parsed file body; fail unless the layouts are exactly `names`. -/
def recordsOf (fixtures : Json) : Except String (Array Record) := do
  let rs ← (← arr fixtures "layouts").mapM record
  unless rs.toList.map (·.name) = names do
    throw s!"the layouts are {rs.toList.map (·.name)}, not {names}"
  pure rs

/-- The records of the file, in the generator's order. -/
def records : Except String (Array Record) := do
  recordsOf (← body text)

-- keep: (a) the reader accepts the file; a malformed file fails the build with the reader's error
#eval fixtureCheck (records.map fun _ => ())

-- keep: (a) the reader rejects a dropped column and a dropped layout
#guard !(do
    let b ← body text
    let ls ← arr b "layouts"
    recordsOf (b.setObjVal! "layouts" (Json.arr (ls.set! 0 (← dropLast ls[0]! "columns"))))
    ).toBool &&
  !(do let b ← body text; recordsOf (← dropLast b "layouts")).toBool

end BinaryJoltQed.Tests.Verifier.RouteWeights
