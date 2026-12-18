import BinaryJoltQed.Tests.Exec.States
import BinaryJoltQed.Exec.Defs.RouterFolds

/-!
# The router folds on Rust's runs

The router folds on the five runs of `fixtures/runs/` at log_T 6, read as in
`Tests/Exec/States.lean`: every entry of every router's `foldTable` at Boolean cycle points, and the
nonzero entries of `foldEntries`, against the spec's formulas on inputs that do not come from the
runtime: the machine's register, RAM and next-PC words, the public row that the raw trace bytes
select, and the raw trace columns; and each fold opened at an entry 1, at a point of the wrong
length, which opens to `none`, and at a point that is not Boolean, against the dense `mle` of the
checked table. The expected dimensions are the spec's arities. About 11 seconds in the interpreter.

At a Boolean cycle point $r_1=j$, entry $(s,h)$ of the fold table
$\sum_{j'}\mathrm{eq}(r_1,j') \,\mathrm{Source}_r[s,j']\,\mathrm{Select}_r[h,j']$ is the bit
$\mathrm{Source}_r[s,j]\wedge\mathrm{Select}_r[h,j]$. The test computes that bit from the spec's
formulas (`Tables.source`, `Tables.select`, `Protocol/Tables/Lane.lean`), not from `sourceWords` or
`selectBit`:

* the register and RAM words are the machine's (`Tests.Exec.States.machine`): `Rv64i.step` on
  the decoded program, with RAM word 0 as `RamRead` at a cycle with no load or store, and the
  next PC is the machine's PC after the cycle;
* the raw trace bytes select the bytecode row of the cycle (`Tests.Exec.Fetched.decodeRow`),
  and the public arrays supply its Imm, FT, PCImm, PC and selector masks (`rowAt`);
* `VariantBits`, `ShouldBranch` and the restored position digits read the raw trace bytes
  (`rawBit`): digit 0 of a chunk is 1 plus the parity of its seven columns.

The test compares every entry of `foldTable` with that bit, and the nonzero entries that
`foldEntries` lists with the entries whose bit is 1, for all five routers at the first
and last cycle and the first load or store, and for each router at the first cycle at which
one of its selector entries is set and the two position chunks hold different digits (or else
the first at which an entry is set), and at the first cycle whose row names the router (its
mask or flag is not zero) with no selector entry set, such as a branch whose `ShouldBranch` is
0. Variant is also checked at the first cycle whose column `Widths.variantEnd` is set, the
column after the last `VariantBits` column. Every router has an entry 1 somewhere.

`openRouterFolds` opens each fold once, at the first entry 1 the test finds, as a point of the
source then the selector coordinates, and at a point of the wrong length, which opens to `none`. An
opening at a Boolean point is the entry, so this checks the coordinate order of `sparseMle`. A third
opening, at a point that is not Boolean, is compared with the dense `mle` of the checked
`foldTable`, which checks the bind itself. The expected arities are the spec's, `Router.toLane`, not
the slot lists that the folds read.

`Exec.openRouterFold_eq` proves the openings for every run and point.
`Tests/Exec/RouterFoldValues.lean` compares them with Rust's own fold values, in
`router_folds.json`.
-/

namespace BinaryJoltQed.Tests.Exec.RouterFolds

open Lean BinaryJoltQed BinaryJoltQed.Exec BinaryJoltQed.Protocol BinaryJoltQed.Rv64i
open BinaryJoltQed.Tests.Verifier.Fixtures BinaryJoltQed.Tests.Exec.Fetched
open BinaryJoltQed.Tests.Exec.States

/-- What the spec's tables read at one cycle: the machine's words and the decoded row. -/
structure Cycle where
  /-- The cycle. -/
  j : Nat
  /-- The machine before the cycle. -/
  m : Snapshot
  /-- The machine's PC after the cycle. -/
  next : Word
  /-- The public row of the decoded bytecode row. -/
  f : FetchedRow

/-- $\mathrm{Source}_r[s,j]$ by the spec's formula. `RamRead` is the machine's RAM word of the
load or store, and RAM word 0 at a cycle with neither, which Rust reads there. Cost: O(1) bit
reads (one raw trace bit for a Variant column). -/
def source (r : Run) (c : Cycle) (rt : Router) (s : Nat) : Bool :=
  let v := s % 64
  let reg (k : Nat) := c.m.regs[k]!.getLsbD v
  let fetched (x : UInt64) := bitOf x v
  match rt with
  | .variant =>
    let words := [reg c.m.rs1, reg c.m.rs2, reg c.m.rd, fetched c.f.imm, fetched c.f.ft,
      fetched c.f.pcImm, fetched c.f.pc, c.next.getLsbD v]
    let z := s - 512
    let column := 512 ≤ s && z < Tables.variantEnd r.adm.widths && z < 256 && rawBit r c.j z
    xor (xor (words.getD (s / 64) false) column) (s == 768)
  | .shift => reg c.m.rs2
  | .memory =>
    if s / 64 = 1 then reg c.m.rd else c.m.ram[c.m.access.getD 0]!.getLsbD v
  | .compare =>
    let words := [reg c.m.rs1, reg c.m.rs2, fetched c.f.imm]
    xor (words.getD (s / 64) false) (s / 64 == 3 && v == 0)
  | .branch => if s / 64 = 0 then fetched c.f.ft else fetched c.f.pcImm

/-- The restored entry of digit `v` of position chunk `d` from the raw bytes: column
$66+7d+v-1$ for $v\ge1$, and 1 plus the parity of the seven columns for $v=0$. Cost: at most
seven raw trace bits. -/
def restored (r : Run) (j d v : Nat) : Bool :=
  let start := 66 + 7 * d
  if v = 0 then !((List.range 7).foldl (fun a w => xor a (rawBit r j (start + w))) false)
  else rawBit r j (start + v - 1)

/-- $\mathrm{Select}_r[h,j]$ by the spec's formula. Cost: at most two `restored` calls and O(1)
bit reads. -/
def select (r : Run) (c : Cycle) (rt : Router) (h : Nat) : Bool :=
  let pos (d v : Nat) := restored r c.j d v
  match rt with
  | .variant => bitOf c.f.variant h
  | .shift => pos 0 (h % 8) && pos 1 (h / 8 % 8) && bitOf c.f.shiftKind (h / 64)
  | .memory => pos 0 (h % 8) && bitOf c.f.accessKind (h / 8)
  | .compare => pos 0 (h % 8) && pos 1 (h / 8 % 8) && bitOf c.f.keyKind (h / 64)
  | .branch => c.f.branch && rawBit r c.j 64

/-- Whether the fetched row names router `rt`: its mask or flag is not zero. Cost: O(1). -/
def names (f : FetchedRow) : Router → Bool
  | .variant => f.variant != 0
  | .shift => f.shiftKind != 0
  | .memory => f.accessKind != 0
  | .compare => f.keyKind != 0
  | .branch => f.branch

/-- The fold table of router `rt` at the Boolean cycle point of `c`, from the run's scan `sc`
and fetched rows `rows`, against the spec's bits at every entry, with the spec's arities
$b_s$, $b_h$; the nonzero entries of `foldEntries` against the entries whose bit is 1, in
increasing order; and the first entry $(s,h)$ whose bit is 1, if any. Cost: the `eq` table of
the point ($T-1$ multiplications and $T-1$ additions); one `foldTable` and one `foldEntries`,
two passes over the $T$ cycles with at most 64 additions per word and selected index each, and
at most $2^{n+1}$ more additions; the $2^{b_s}$ source and $2^{b_h}$ selector bits of the
spec's formulas; and $O(2^n)$ comparisons, $n=b_s+b_h\le17$. -/
def checkTable (r : Run) (sc : Array Reads × State) (rows : Array FetchedRow) (c : Cycle)
    (rt : Router) : Except String (Option (Nat × Nat)) := do
  let sb := rt.toLane.sourceBits
  let hb := rt.toLane.selectBits
  let E := eqTable (boolPoint r.logT c.j)
  let table := foldTable (inputs r) sc E rows rt
  unless table.size = 2 ^ (sb + hb) do
    throw s!"{r.name}: the {repr rt} fold table has {table.size} entries, not 2^{sb + hb}"
  let src := ((List.range (2 ^ sb)).map (source r c rt)).toArray
  let sel := ((List.range (2 ^ hb)).map (select r c rt)).toArray
  let mut one := none
  let mut expected := #[]
  for h in List.range (2 ^ hb) do
    for s in List.range (2 ^ sb) do
      let bit := src[s]! && sel[h]!
      unless table[s + 2 ^ sb * h]! = ofBit bit do
        throw s!"{r.name}: the {repr rt} fold at source {s}, selector {h}, cycle {c.j} \
          differs from the spec's bits"
      if bit then
        expected := expected.push (s + 2 ^ sb * h, ofBit true)
        if one.isNone then one := some (s, h)
  let entries := (foldEntries (inputs r) sc E rows rt).filter (·.2 != 0)
  unless entries = expected.toList do
    throw s!"{r.name}: the nonzero occupied entries of the {repr rt} fold at cycle {c.j} are \
      not its entries 1"
  pure one

/-- The openings by `openRouterFolds` of the fold of `rt` at the Boolean cycle point `j`, with
the spec's arities: at the entry `(s, h)`, which must open to 1; at a point of the wrong length,
which must open to `none`; and at a point that is not Boolean, which must open to the dense
`mle` of `foldTable`, whose entries `checkTable` compared with the spec's bits. The last point
checks the sparse bind at coordinates other than 0 and 1. Cost: that of `openRouterFolds` on
three points: the `eq` table ($T-1$ multiplications), the fetch of the $T$ rows, and per point
of the right length one `foldEntries` and one `sparseMle` on its $k$ entries (at most
$\min(nk,2^n-1)$ multiplications and $2\min(nk,2^n-1)+1$ additions); and for the dense value a
second `eq` table ($T-1$ multiplications), a second fetch of the $T$ rows, one `foldTable` and
one `mle` ($2^n-1$ multiplications), $n\le17$. -/
def checkOpening (r : Run) (sc : Array Reads × State) (rt : Router) (j s h : Nat) :
    Except String Unit := do
  let sb := rt.toLane.sourceBits
  let hb := rt.toLane.selectBits
  let base := inputs r
  let inp := { base with points := { base.points with r₁ := boolPoint r.logT j } }
  let x := Array.ofFn (n := sb + hb) fun i => fe (0x9e3779b97f4a7c15 * (i.val + 3) + 7)
  let dense := mle x (foldTable inp sc (eqTable inp.points.r₁) (fetchRows inp) rt)
  let us := [(rt, boolPoint sb s ++ boolPoint hb h), (rt, boolPoint (sb + hb + 1) 0), (rt, x)]
  unless openRouterFolds inp sc us = [some 1, none, some dense] do
    throw s!"{r.name}: the {repr rt} fold opens at source {s}, selector {h}, cycle {j} to a \
      value other than its entry 1, at a point of the wrong length to a value, or at a point \
      that is not Boolean to a value other than the dense extension"

/-- The five routers. Cost: O(1). -/
def routers : List Router := [.variant, .shift, .memory, .compare, .branch]

/-- All checks on every run at log_T 6, with the cases checked; every router has an entry 1, and
each fold is opened once, at the first entry 1 found. Cost: per run, the machine run, the $T$
decoded rows, and at most 26 `checkTable` calls (five per router and one more for Variant) on
tables of at most $2^{17}$ entries; five openings in all. -/
def check : Except String Unit := do
  let mut checked := []
  let mut ones : List Router := []
  for r in ← runs do
    unless r.logT = 6 do continue
    let ms ← machine r
    let sc := scan (inputs r)
    let fetched := fetchRows (inputs r)
    let t := 2 ^ r.logT
    let mut rows := #[]
    for j in List.range t do
      rows := rows.push (rowAt r (← decodeRow r j))
    let cycle (j : Nat) : Cycle := ⟨j, ms[j]!, ms[j + 1]!.pc, rows[j]!⟩
    let access := (List.range t).find? fun j => ms[j]!.access.isSome
    let column := (List.range t).find? fun j => rawBit r j (Tables.variantEnd r.adm.widths)
    let mut tables : List (Router × Nat) :=
      routers.flatMap fun rt => ([0, t - 1] ++ access.toList).eraseDups.map (rt, ·)
    tables := tables ++ column.toList.map (.variant, ·)
    for rt in routers do
      let selects (j : Nat) :=
        (List.range (2 ^ rt.toLane.selectBits)).any (select r (cycle j) rt)
      let digits (j : Nat) (d : Nat) := (List.range 8).filter (restored r j d)
      let swept := ((List.range t).find? fun j => selects j && digits j 0 != digits j 1).orElse
        fun _ => (List.range t).find? selects
      let named := (List.range t).find? fun j => names rows[j]! rt && !selects j
      tables := tables ++ (swept.toList ++ named.toList).map (rt, ·)
    for (rt, j) in tables.eraseDups do
      if let some (s, h) ← checkTable r sc fetched (cycle j) rt then
        unless ones.contains rt do
          ones := ones ++ [rt]
          checkOpening r sc rt j s h
    checked := checked ++ [(r.name.splitOn " " |>.head!, r.logT)]
  let expected := cases.filter (·.2 = 6)
  unless checked = expected do throw s!"checked the router folds {checked}, not {expected}"
  for rt in routers do
    unless ones.contains rt do throw s!"no {repr rt} fold has an entry 1"

-- keep: (c) every entry of every router fold table, at Boolean cycle points of Rust's runs, is
-- the product of the source bit of the machine's words and the selector bit of the decoded row
#eval fixtureCheck check

end BinaryJoltQed.Tests.Exec.RouterFolds
