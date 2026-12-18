import BinaryJoltQed.Tests.Verifier.Runs
import BinaryJoltQed.Exec.Defs.Fetched

/-!
# Fetched fields and static columns on Rust's runs

The fifteen standard runs of `fixtures/runs/` (five programs at trace exponents 6, 8 and 10), read as
executable inputs: the committed rows are the run's trace table, the tail of the opening section
(`Tests/Verifier/Runs.lean`), and the public rows are the admitted program's. One fixture check
asserts on each run that every cycle selects one bytecode row; that on every cycle the fetched row
is the public row that a separate decoder reads from the raw trace bytes; that the decoded row
indices of the first and last cycles are the rows of Rust's entry and final PCs, and the fetched PCs
those PCs; and that the weighted table at the last cycle is the final row's indicator. At log_T 6 it
also asserts that `openFetched .pc` at the Boolean points of cycle 0 gives the bits of the entry PC,
and that `openBytecodeClaim` with one fold set at Boolean cycle points matches the decoded rows;
four or six folds and points of the wrong length open to `none`. On every bytecode row, including
invalid and padding rows, all 256 lanes of `openStaticAll` and `openStatic` are Rust's packed rows
(`packed_rows` of `initialized.json`), and at a point that is not Boolean `openStaticAll` is the
`eq` extension of Rust's lanes. The check fails if no run has an invalid row.

In detail, for each run:

* every cycle's bytecode address selects exactly one row (`supportRows`), as an honest trace
  does;
* `decodeRow` reads each cycle's bytecode row from the raw trace bytes on its own: the set
  indicator of each chunk of `Layout.bytecodeChunks`, digit 0 when none is set. On every cycle
  `fetchRow` is the public row at that index (`rowAt`), so its PC is $\mathrm{pc_{base}}+4k$;
* the decoded row of cycle 0 is the program's entry PC's row and that of the last cycle the
  header's final PC's row, and so are the fetched PCs, all Rust values;
* the weighted bytecode table with weight one on the last cycle is the indicator of the final
  PC's row;
* at log_T 6, `openFetched .pc` at the Boolean point (bit `i`, cycle 0) is bit `i` of the entry
  PC, and a point of the wrong length opens to `none`;
* at log_T 6, `openBytecodeClaim` with one fold set and Boolean cycle points is, at each row,
  whether the cycle that fold selects decodes to that row; four or six folds, a cycle point
  $r_3$, $r_4$ or $r_5$ of the wrong length, and an address point of the wrong length open to
  `none`;
* on every one of the $2^b$ bytecode rows, valid, invalid and padding alike, `openStaticAll`
  and `openStatic` at the row's Boolean point give the 256 lanes of Rust's packed row
  (`packed_rows` of `initialized.json`, `PublicProgram::rows()`); at a point that is not
  Boolean, each entry of `openStaticAll` is the extension of Rust's lane through the `eq`
  table; points of the wrong length and columns outside the packed sheet open to `none`. The
  cases must include an invalid row. No row of Rust's fixture programs sets lane 171 (the access
  window flag) or lanes 205 and 206 (the two upper `PC + imm` windows), so those lanes are
  checked only at zero.
-/

namespace BinaryJoltQed.Tests.Exec.Fetched

open Lean BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Exec
open BinaryJoltQed.Protocol
open BinaryJoltQed.Tests.Verifier.Fixtures BinaryJoltQed.Tests.Verifier.Runs

/-- Points and challenges all zero: the fetched, weighted and static openings read none. -/
def noPoints : Points F128 :=
  { θ := 0, τ := #[], ρ₁ := #[], r₁ := #[], x := #[], r₃ := #[], τOut := #[], aRam := #[],
    r₄ := #[], r₅ := #[], aBc := #[], r₆ := #[], laneA := 0, laneB := 0,
    γRead := fun _ => 0, γProtect := 0, γRamVal := fun _ => 0, γBc := fun _ => 0, γRamRa := fun _ => 0,
    δ := fun _ => 0, μ := #[] }

/-- One Rust run as executable inputs. -/
structure Run where
  /-- `program log_T`, for messages. -/
  name : String
  /-- The trace exponent. -/
  logT : Nat
  /-- The admitted statement. -/
  adm : Admitted
  /-- The trace table bytes, 32 per cycle. -/
  trace : ByteArray
  /-- Rust's packed bytecode rows, four words each. -/
  packed : Array (Vector UInt64 4)
  /-- The inputs: the trace table and the admitted public rows. -/
  inp : Inputs F128

/-- Run `run` of program record `record`. -/
def loadRun (program : String) (record run : Json) : Except String Run := do
  let proof ← ofHex (← str run "proof")
  let (h, _) ← runHeader run proof
  let logT := h.logT.toNat
  let adm ← admitted (← statement record) h
  let table ← get run "trace_table"
  let trace := proof.extract (← nat table "start") (← nat table "end")
  let p := adm.program
  let packed ← packedRows record
  pure { name := s!"{program} log_T {logT}", logT, adm, trace, packed,
         inp := { logT, widths := Widths.ofChunkWidths adm.widths,
                  lowestAddress := p.lowestAddress, committed := ⟨trace⟩,
                  pub := p.rows.withRam p.pcBase #[] default adm.program.entryPc adm.finalPc,
                  inputWords := #[], protectedWords := [], points := noPoints } }

/-- Every run of every program. -/
def runs : Except String (List Run) := do
  let programs ← body initialized
  let mut out := []
  for text in files do
    let file ← body text
    let program ← str file "program"
    let record ← programNamed programs program
    for run in ← arr file "runs" do
      out := out ++ [← loadRun program record run]
  pure out

/-- The Boolean point of the `n` low bits of `v`, low bit first. -/
def boolPoint (n v : Nat) : Array F128 := Array.ofFn (n := n) fun i => if v.testBit i then 1 else 0

/-- The field element of a bit. -/
def ofBit (b : Bool) : F128 := if b then 1 else 0

/-- The bytecode row of a PC. -/
def rowOf (r : Run) (pc : UInt64) : Nat := (pc.toNat - r.adm.program.pcBase.toNat) / 4

/-- Every cycle selects one row. -/
def checkSupport (r : Run) : Except String Unit := do
  for j in List.range (2 ^ r.logT) do
    let s := supportRows r.inp.committed j r.inp.widths.bytecodeChunks
    unless s.length = 1 do throw s!"{r.name}: cycle {j} selects {s.length} rows"

/-- Column `y` of cycle `j`, read from the raw bytes: bit `y % 8` of byte `32 j + y / 8`. -/
def rawBit (r : Run) (j y : Nat) : Bool := (r.trace.get! (32 * j + y / 8)).toNat.testBit (y % 8)

/-- The bytecode row of cycle `j`, decoded from the raw bytes and the spec's chunk layout: each
chunk `(s, w)` stores digits `1 … 2^w - 1` at columns `s, s + 1, …`; its digit is the one whose
column is set, 0 when none is. Two set columns in one chunk is an error. -/
def decodeRow (r : Run) (j : Nat) : Except String Nat := do
  let mut row := 0
  let mut shift := 0
  for (s, w) in Layout.bytecodeChunks r.adm.widths do
    let set := (List.range (2 ^ w - 1)).filter fun d => rawBit r j (s + d)
    let digit ← match set with
      | [] => pure 0
      | [d] => pure (d + 1)
      | _ => throw s!"{r.name}: cycle {j} sets {set.length} digits of the chunk at column {s}"
    row := row + digit * 2 ^ shift
    shift := shift + w
  pure row

/-- The fetched row of a cycle at row `k`, read directly from the public arrays. -/
def rowAt (r : Run) (k : Nat) : FetchedRow :=
  let d := r.inp.pub
  let pc := d.pcBase + (4 * k).toUInt64
  { pc, ft := pc + 4, imm := d.imm.getD k 0, pcImm := d.pcImm.getD k 0,
    variant := d.variant.getD k 0, shiftKind := d.shiftKind.getD k 0,
    accessKind := d.accessKind.getD k 0, keyKind := d.keyKind.getD k 0,
    rs1Ra := d.rs1Ra.getD k 0, rs2Ra := d.rs2Ra.getD k 0, rdWa := d.rdWa.getD k 0,
    branch := bitOf (d.flags.getD k 0).toUInt64 0, store := bitOf (d.flags.getD k 0).toUInt64 1 }

/-- The decoded rows of every cycle; on each cycle `fetchRow` is the public row at the decoded
index, so its PC is $\mathrm{pc_{base}}+4k$. -/
def checkCycles (r : Run) : Except String (List Nat) := do
  let mut rows := []
  for j in List.range (2 ^ r.logT) do
    let k ← decodeRow r j
    let fetched := fetchRow r.inp j
    unless fetched.pc = r.inp.pub.pcBase + (4 * k).toUInt64 do
      throw s!"{r.name}: the fetched PC of cycle {j} is not the PC of its decoded row {k}"
    unless fetched = rowAt r k do
      throw s!"{r.name}: the fetched row of cycle {j} is not public row {k}"
    rows := k :: rows
  pure rows.reverse

/-- The decoded rows and fetched PCs of the first and last cycles are Rust's entry and final
PC. -/
def checkEnds (r : Run) (rows : List Nat) : Except String Unit := do
  unless rows.head? = some (rowOf r r.adm.program.entryPc) do
    throw s!"{r.name}: cycle 0 does not decode to the entry PC's row"
  unless rows.getLast? = some (rowOf r r.adm.finalPc) do
    throw s!"{r.name}: the last cycle does not decode to the final PC's row"
  unless (fetchRow r.inp 0).pc = r.adm.program.entryPc do
    throw s!"{r.name}: the fetched PC of cycle 0 is not the entry PC"
  unless (fetchRow r.inp (2 ^ r.logT - 1)).pc = r.adm.finalPc do
    throw s!"{r.name}: the fetched PC of the last cycle is not the final PC"

/-- Weight one on the last cycle gives the indicator of the final PC's row. -/
def checkWeighted (r : Run) : Except String Unit := do
  let t := 2 ^ r.logT
  let E := Array.ofFn (n := t) fun j => ofBit (j.val = t - 1)
  let k := rowOf r r.adm.finalPc
  let expected := Array.ofFn (n := 2 ^ r.inp.widths.logKBytecode) fun i => ofBit (i.val = k)
  unless bytecodeWeighted r.inp E = expected do
    throw s!"{r.name}: the weighted table is not the final row's indicator"

/-- `openFetched .pc` at (bit `i`, cycle 0) is bit `i` of the entry PC. -/
def checkPcOpening (r : Run) : Except String Unit := do
  let entry := r.adm.program.entryPc
  for i in List.range 64 do
    let u := boolPoint 6 i ++ boolPoint r.logT 0
    unless openFetched r.inp .pc u = some (ofBit (entry.toNat.testBit i)) do
      throw s!"{r.name}: the PC opening at bit {i} of cycle 0 differs from the entry PC"
  unless openFetched r.inp .pc (boolPoint r.logT 0) = none do
    throw s!"{r.name}: a point of the wrong length opens"

/-- The bytecode claim at Boolean cycle points, with one fold set at a time: the cycle weight is
then the indicator of one cycle (router at $r_3$, read at $r_4$, value at $r_5$, entry at cycle
0, next at the cycle after $r_3$), so the claim at row `k` is 1 exactly when that cycle decodes
to row `k`. Fold counts other than five and points of the wrong length open to `none`. -/
def checkClaim (r : Run) (rows : List Nat) : Except String Unit := do
  let logT := r.logT
  let b := r.inp.widths.logKBytecode
  let (c₃, c₄, c₅) := (5, 17, 2 ^ logT - 1)
  let inp := { r.inp with points := { noPoints with
    r₃ := boolPoint logT c₃, r₄ := boolPoint logT c₄, r₅ := boolPoint logT c₅ } }
  for (e, c) in [(0, c₃), (1, c₄), (2, c₅), (3, 0), (4, c₃ + 1)] do
    let folds := Array.ofFn (n := 5) fun i => ofBit (i.val = e)
    for k in List.range (2 ^ b) do
      unless openBytecodeClaim inp folds (boolPoint b k) = some (ofBit (rows[c]! = k)) do
        throw s!"{r.name}: fold {e} of the bytecode claim at row {k} is not cycle {c}'s row"
  let folds : Array F128 := #[1, 1, 1, 1, 1]
  let u := boolPoint b 0
  unless openBytecodeClaim inp (folds.push 1) u = none ∧
      openBytecodeClaim inp folds.pop u = none do
    throw s!"{r.name}: the bytecode claim opens with a fold count other than five"
  let long := boolPoint (logT + 1) 0
  let short := boolPoint (logT - 1) 0
  for (name, pts) in [("r₃", { inp.points with r₃ := long }),
      ("r₄", { inp.points with r₄ := long }), ("r₅", { inp.points with r₅ := short })] do
    unless openBytecodeClaim { inp with points := pts } folds u = none do
      throw s!"{r.name}: the bytecode claim opens with {name} of the wrong length"
  unless openBytecodeClaim inp folds (boolPoint (b + 1) 0) = none do
    throw s!"{r.name}: the bytecode claim opens at an address point of the wrong length"

/-- Lane `y` of Rust's packed row `k`: bit `y % 64` of word `y / 64`. -/
def rustLane (r : Run) (k y : Nat) : Bool :=
  ((r.packed.getD k (Vector.replicate 4 0)).toArray.getD (y / 64) 0).toNat.testBit (y % 64)

/-- A field element from the low 128 bits of `x`. -/
def fe (x : Nat) : F128 := BF128Ghash.ofBitVec (BitVec.ofNat 128 x)

/-- `openStaticAll` and `openStatic` at the Boolean point of every row are Rust's 256 lanes, and
`openStaticAll` at a point that is not Boolean is the `eq` extension of Rust's lanes. Returns
the number of invalid rows. -/
def checkStatic (r : Run) : Except String Nat := do
  let b := r.inp.widths.logKBytecode
  unless r.packed.size = 2 ^ b do throw s!"{r.name}: {r.packed.size} packed rows"
  let mut invalid := 0
  for k in List.range (2 ^ b) do
    let u := boolPoint b k
    let some a := openStaticAll r.inp u | throw s!"{r.name}: row {k} opens no static columns"
    unless a.size = 256 do throw s!"{r.name}: row {k} opens {a.size} static columns"
    for y in List.range 256 do
      let bit := ofBit (rustLane r k y)
      unless a[y]! = bit do
        throw s!"{r.name}: lane {y} of row {k} differs from Rust's packed row"
      unless openStatic r.inp (.bytecodeColumn y) u = some bit do
        throw s!"{r.name}: static column {y} at row {k} differs from Rust's packed row"
    unless openStatic r.inp (.bytecodeColumn 256) u = none ∧
        openStatic r.inp (.imageColumn 0) u = none do
      throw s!"{r.name}: a column outside the packed sheet opens"
    if (r.inp.pub.flags.getD k 0) &&& 4 = 0 then invalid := invalid + 1
  let u := Array.ofFn (n := b) fun i => fe (0x9e3779b97f4a7c15 * (i.val + 1) + r.logT)
  let some a := openStaticAll r.inp u | throw s!"{r.name}: the point opens no static columns"
  let weights := eqTable u
  for y in List.range 256 do
    unless a[y]! = mleBool weights (rustLane r · y) do
      throw s!"{r.name}: static column {y} differs from Rust's lanes at a point"
  unless openStaticAll r.inp (boolPoint (b + 1) 0) = none do
    throw s!"{r.name}: a point of the wrong length opens the static columns"
  pure invalid

/-- All checks on every run, with the cases checked. -/
def check : Except String Unit := do
  let mut checked := []
  let mut invalid := 0
  for r in ← runs do
    checkSupport r
    let rows ← checkCycles r
    checkEnds r rows
    checkWeighted r
    if r.logT = 6 then
      checkPcOpening r
      checkClaim r rows
    invalid := invalid + (← checkStatic r)
    checked := checked ++ [(r.name.splitOn " " |>.head!, r.logT)]
  unless invalid > 0 do throw "no case has an invalid bytecode row"
  checkCases "fetched" checked

end BinaryJoltQed.Tests.Exec.Fetched
