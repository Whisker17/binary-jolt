import BinaryJoltQed.Tests.Exec.States
import BinaryJoltQed.Exec.Defs.RouterFolds

/-!
# The router fold openings against Rust's fold values

The check of Lean's slot lists against Rust's fold values: on the five records of
`fixtures/router_folds.json`, `openRouterFolds` at Rust's seeded $r_1$ and at Rust's short point
$x$, read at Lean's `sourceSlots` and then `selectSlots`, equals Rust's fold value for each router.
Each record's folds are opened on the fixture run of the same program at log_T 6. Rust's generator
reads its own slot lists for both the value and the point; this test reads the point at Lean's slot
lists, so it checks Lean's slot lists against the values that Rust's slot lists give.

`fixtures/router_folds.json` records, for each of the five programs at log_T 6, a seeded cycle
point $r_1$, a seeded short point $x$ of 17 coordinates, and the value of each router's fold at
$r_1$, read at the router's restriction of $x$, from the prover's dense test oracle
(`crates/binary-jolt-prover/src/state/router.rs::BinaryProofState::fold_with_readout`), in `ROUTERS` order: Variant,
Shift, Memory, Compare, Branch.

For each record, the test takes the run of the same program at log_T 6 (`Tests.Exec.States`),
sets its cycle point to $r_1$, and opens every router's fold with `openRouterFolds` at the point
that Lean's own slot lists give: $x$ read at `sourceSlots r` and then at `selectSlots r`
(`Exec/Defs/Routers.lean`). Each opening must equal the recorded value.

The generator's own cross-checks read Rust's slot lists for both the value and the point, so
they cannot see an error in a router's slot map. This test reads the slot map from Lean, so it
checks Lean's slot lists against the values that Rust's slot lists give.
-/

namespace BinaryJoltQed.Tests.Exec.RouterFoldValues

open Lean BinaryJoltQed BinaryJoltQed.Exec BinaryJoltQed.Protocol
open BinaryJoltQed.Tests.Verifier.Fixtures BinaryJoltQed.Tests.Exec.Fetched
open BinaryJoltQed.Tests.Exec.States BinaryJoltQed.Verifier.Transcript

/-- `fixtures/router_folds.json`. -/
def text : String := include_str "../../../fixtures/router_folds.json"

/-- One program's record. -/
structure Record where
  /-- The program. -/
  program : String
  /-- The trace exponent. -/
  logT : Nat
  /-- The cycle point $r_1$, low variable first. -/
  r1 : Array F128
  /-- The short point $x$, low variable first. -/
  x : Array F128
  /-- The fold value of each router, in `ROUTERS` order. -/
  folds : List F128

/-- An array field of exactly `n` field elements. Cost: $O(n)$. -/
def fieldsN (j : Json) (k : String) (n : Nat) : Except String (Array F128) := do
  let xs ← (← arr j k).mapM fun c => do field (← c.getStr?)
  unless xs.size = n do throw s!"{k} has {xs.size} entries, not {n}"
  pure xs

/-- The record of one program; $r_1$ has `log_T` coordinates. Cost: O(1). -/
def record (j : Json) : Except String Record := do
  let logT ← nat j "log_T"
  pure { program := ← str j "program", logT, r1 := ← fieldsN j "r_1" logT,
         x := ← fieldsN j "x" 17, folds := (← fieldsN j "folds" 5).toList }

/-- The routers in `ROUTERS` order, the order of `Record.folds`. Cost: O(1). -/
def routers : List Router := [.variant, .shift, .memory, .compare, .branch]

/-- The opening point of router `rt` from the short point `x`, by Lean's slot lists: `x` at the
source slots, then at the selector slots. Cost: at most 17 lookups. -/
def pointOf (x : Array F128) (rt : Router) : Array F128 :=
  ((sourceSlots rt ++ selectSlots rt).map (x[·]!)).toArray

/-- The openings of the five folds of the run `r` at the record `rec`. Cost: one
`openRouterFolds` call on five points: the `eq` table of $r_1$ ($T-1$ multiplications), the
fetch of the $T$ rows, and per router one pass over the cycles and one `sparseMle` (at most
$\min(nk,2^n-1)$ multiplications and $2\min(nk,2^n-1)+1$ additions on $k$ occupied entries,
$n\le17$); and the scan of the run. -/
def openingsOf (r : Run) (rec : Record) : List (Option F128) :=
  let base := inputs r
  let inp := { base with points := { base.points with r₁ := rec.r1 } }
  openRouterFolds inp (scan inp) (routers.map fun rt => (rt, pointOf rec.x rt))

/-- Every record against the run of its program, with the programs checked in the generator's
order. Cost: per record, one `openingsOf`. -/
def check : Except String Unit := do
  let rs ← runs
  let records ← (← arr (← body text) "records").mapM record
  let mut checked := []
  for rec in records do
    let some r := rs.find? (·.name = s!"{rec.program} log_T {rec.logT}")
      | throw s!"no run of {rec.program} at log_T {rec.logT}"
    let got := openingsOf r rec
    unless got = rec.folds.map some do
      let bad := (routers.zip (got.zip rec.folds)).filter (fun p => p.2.1 != some p.2.2)
      throw s!"{rec.program}: the folds of {bad.map (repr ·.1)} differ from Rust's values"
    checked := checked ++ [(rec.program, rec.logT)]
  let expected := cases.filter (·.2 = 6)
  unless checked = expected do throw s!"checked the router fold values {checked}, not {expected}"

-- keep: (b) Lean's opening of every router fold, at the point that Lean's slot lists read from
-- Rust's short point, is Rust's fold value on each of the five runs at log_T 6
#eval fixtureCheck check

end BinaryJoltQed.Tests.Exec.RouterFoldValues
