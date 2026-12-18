import BinaryJoltQed.Exec.Defs.Committed

/-!
# Fetched fields, the weighted bytecode table and the static columns

The runtime side of the fetched virtual polynomials, the bytecode address claim and the static
bytecode columns, with no Mathlib: `supportRows` (the bytecode rows that a cycle's chunk digits
select), `fetchRow` (each fetched word as the XOR over the support), `bytecodeWeighted` (the
weighted bytecode table), `packedBit` (lane `y` of Rust's packed bytecode row, read from the
row's fields `packedRow`), and the openings `openFetched`, `openBytecodeClaim`, `openStatic` and
`openStaticAll`. `openBytecodeClaim` takes the folds as a parameter in Rust's `CycleWeight`
order, exactly five, and gives `none` unless $r_3$, $r_4$ and $r_5$ each have `logT`
coordinates; it sums over the cycles the cycle weight times the product of the chunk
evaluations, with `eq` tables of $\sum_c 2^{w_c}$ entries. `openStaticAll` is the evaluator that
`memory.bytecode` calls (`Verifier/Stages/Memory/Bytecode.lean`): it opens all 256 static columns
in one pass over the packed rows, reads each row's fields once and adds at its set lanes, with a
low and a high `eq` table.
`Exec/Fetched.lean` and `Exec/FetchedOpenings.lean` prove each definition equal to its spec
table.

In detail:

- `Widths.bytecodeChunks`: the `(start, width)` pairs of the bytecode chunks, Rust's
  `Layout::bytecode_ra`, placed by `startAtNat` of `Exec/Defs/Committed.lean`
  (`Layout.bytecodeChunks` imports Mathlib).
- `supportRows c j chunks`: the bytecode rows `k` with $\mathrm{BcRa}[k,j]=1$ at cycle `j`, the
  product of the restored chunk supports. An honest trace has one row per cycle; in general a
  cycle can select up to $2^b$ rows, and nothing here assumes a chunk is one-hot.
- `fetchRow inp j`: the fetched fields of cycle `j`, the XOR of the words, masks and flags of
  every row in the support.
- `bytecodeWeighted inp E`: $R_E[k]=\sum_j E(j)\,\mathrm{BcRa}[k,j]$ for any weights `E`.
- `packedBit lowestAddress d k y`: lane `y` of the packed public bytecode row `k`, the spec's
  `Protocol.packedSheet` read from the runtime arrays through the row's fields `packedRow`.
- `openFetched`, `openBytecodeClaim`, `openStatic`: the openings of the thirteen fetched
  fields, of `bytecodeAddressClaim` and of one static bytecode column at a runtime point.
  `openBytecodeClaim` sums over cycles the combined weight times `cycleClaim`, the product of
  the chunk evaluations at the cycle; its address `eq` tables have $\sum_c 2^{w_c}$ entries,
  and its cycle weights take three `eq` tables of $2^{\mathit{logT}}$ entries.
- `openStaticAll`: all 256 static bytecode columns in one pass over the packed rows, each row
  weighted by the product of a low and a high `eq` table of about $2^{b/2}$ entries each. Each
  row's fields are read once and its weight is added only at its set lanes. It is the evaluator
  that `memory.bytecode` calls (`Verifier/Stages/Memory/Bytecode.lean`); `openStatic` is the
  one-column form of the theorems.

`openBytecodeClaim` takes the five public bytecode folds as a parameter. They are derived values
computed by `EvalContext.bytecodeFolds` (see `docs/executable-layer.md`).

This module imports only core and the generated id enums, through `Exec/Defs/Committed.lean`,
whose `sumRange` it uses.
-/

namespace BinaryJoltQed.Exec

open Protocol

/-! ## Bytecode chunk layout -/

/-- `(start, width)` of each bytecode chunk, least significant first: the RAM chunks are placed
from column 81, then the bytecode chunks, as `Layout::from_widths` places them after the
`FIXED_COLUMNS` columns (`crates/binary-jolt-arith/src/layout.rs::from_widths`,
`crates/binary-jolt-arith/src/layout.rs::FIXED_COLUMNS`). Rust: `Layout::bytecode_ra`
(`crates/binary-jolt-arith/src/layout.rs::bytecode_ra`), placed by `startAtNat`
(`Exec/Defs/Committed.lean`). -/
def Widths.bytecodeChunks (w : Widths) : List (Nat × Nat) :=
  (List.range w.bytecode.length).map fun i =>
    (startAtNat 81 (w.ram ++ w.bytecode) (w.ram.length + i), w.bytecode.getD i 0)

/-! ## Support of a cycle -/

/-- The XOR of `g 0, …, g (n - 1)`. -/
def xorUpTo (g : Nat → Bool) : Nat → Bool
  | 0 => false
  | n + 1 => xorUpTo g n ^^ g n

/-- The restored entry $e_{c,v}[j]$ of digit `v` of the chunk with stored digit `v ≥ 1` at
column `s + v - 1`: the stored bit for `v ≥ 1`, and for `v = 0` the complement of the parity of
the `2^w - 1` stored bits (the spec's `Tables.restoredEntry` over $\mathbb{F}_2$). -/
def chunkBit (c : Committed) (j s w v : Nat) : Bool :=
  if v = 0 then !xorUpTo (fun x => c.bit j (s + x)) (2 ^ w - 1) else c.bit j (s + v - 1)

/-- The digits of chunk `(s, w)` whose restored entry is 1 at cycle `j`, increasing. -/
def chunkDigits (c : Committed) (j s w : Nat) : List Nat :=
  (List.range (2 ^ w)).filter (chunkBit c j s w)

/-- The rows `k` with $\prod_c e_{c,k^{(c)}}[j]=1$ over the chunks `chunks` (least significant
first): the digit of the first chunk plus $2^w$ times a row of the rest. -/
def supportRows (c : Committed) (j : Nat) : List (Nat × Nat) → List Nat
  | [] => [0]
  | (s, w) :: cs =>
    (supportRows c j cs).flatMap fun r => (chunkDigits c j s w).map fun v => v + 2 ^ w * r

/-! ## Fetched rows -/

/-- The fetched fields of one cycle. Words (`pc`, `ft`, `imm`, `pcImm`) are 64-bit words, the
selector fields are masks whose bit `q` is the fetched indicator at `q`, and the flags are
bits. -/
structure FetchedRow where
  /-- `PC`. -/
  pc : UInt64
  /-- `FT`. -/
  ft : UInt64
  /-- `Imm`. -/
  imm : UInt64
  /-- `PCImm`. -/
  pcImm : UInt64
  /-- The `Variant` mask. -/
  variant : UInt64
  /-- The `ShiftKind` mask. -/
  shiftKind : UInt64
  /-- The `AccessKind` mask. -/
  accessKind : UInt64
  /-- The `KeyKind` mask. -/
  keyKind : UInt64
  /-- The `Rs1Ra` mask. -/
  rs1Ra : UInt64
  /-- The `Rs2Ra` mask. -/
  rs2Ra : UInt64
  /-- The `RdWa` mask. -/
  rdWa : UInt64
  /-- `Branch`. -/
  branch : Bool
  /-- `Store`. -/
  store : Bool
  deriving Repr, Inhabited, DecidableEq

/-- The PC of bytecode row `k`, $\mathrm{pc}_{\rm base}+4k$ modulo $2^{64}$ (`PublicRows.pc`). -/
def rowPc (d : PublicData) (k : Nat) : UInt64 := d.pcBase + (4 * k).toUInt64

/-- The XOR of `g k` over the rows `ks`. -/
def xorWords (ks : List Nat) (g : Nat → UInt64) : UInt64 := ks.foldl (fun a k => a ^^^ g k) 0

/-- The XOR of the bits `g k` over the rows `ks`. -/
def xorBits (ks : List Nat) (g : Nat → Bool) : Bool := ks.foldl (fun a k => a ^^ g k) false

/-- The fetched fields of cycle `j` on the bytecode chunks `chunks`: the XOR over the support. -/
def fetchRowAt (chunks : List (Nat × Nat)) (c : Committed) (d : PublicData) (j : Nat) :
    FetchedRow :=
  let ks := supportRows c j chunks
  { pc := xorWords ks (rowPc d)
    ft := xorWords ks fun k => rowPc d k + 4
    imm := xorWords ks (d.imm.getD · 0)
    pcImm := xorWords ks (d.pcImm.getD · 0)
    variant := xorWords ks (d.variant.getD · 0)
    shiftKind := xorWords ks (d.shiftKind.getD · 0)
    accessKind := xorWords ks (d.accessKind.getD · 0)
    keyKind := xorWords ks (d.keyKind.getD · 0)
    rs1Ra := xorWords ks (d.rs1Ra.getD · 0)
    rs2Ra := xorWords ks (d.rs2Ra.getD · 0)
    rdWa := xorWords ks (d.rdWa.getD · 0)
    branch := xorBits ks fun k => flagOf (d.flags.getD k 0) 0
    store := xorBits ks fun k => flagOf (d.flags.getD k 0) 1 }

/-- The fetched fields of cycle `j` of the inputs. -/
def fetchRow {α : Type} (inp : Inputs α) (j : Nat) : FetchedRow :=
  fetchRowAt inp.widths.bytecodeChunks inp.committed inp.pub j

/-- The fetched fields of every cycle, $2^{\mathit{logT}}$ rows. -/
def fetchRows {α : Type} (inp : Inputs α) : Array FetchedRow :=
  Array.ofFn (n := 2 ^ inp.logT) fun j => fetchRow inp j.val

/-! ## Static bytecode columns -/

/-- The `rv64i` variants with an access (`hasAccess`), as a mask over the 64 variant slots:
slots 15–25 and 40–43. `Exec/Fetched.lean` checks it against `variantAt` and `hasAccess`
(`line_for(cfg).access.is_some()`, `crates/binary-jolt-arith/src/codec.rs::encode`). -/
def accessMask : UInt64 := 0xF0003FF8000

/-- The high 32-bit word of a 64-bit word. -/
def highWordOf (w : UInt64) : UInt32 := (w >>> 32).toUInt32

/-- The fields of packed public bytecode row `k` that its lanes read, so that a pass over all
lanes reads the public arrays once per row. -/
structure PackedRow where
  /-- The `Valid` flag; an invalid row has no lane set. -/
  valid : Bool
  /-- `Variant`. -/
  variant : UInt64
  /-- `Rs1Ra`. -/
  rs1Ra : UInt64
  /-- `Rs2Ra`. -/
  rs2Ra : UInt64
  /-- `RdWa`. -/
  rdWa : UInt64
  /-- `Imm`. -/
  imm : UInt64
  /-- `PCImm`. -/
  pcImm : UInt64
  /-- The variant has an access (`accessMask`). -/
  access : Bool
  /-- The high word of `imm` is one above that of `-2048 - lowestAddress`. -/
  immAbove : Bool
  /-- The high word of `pcImm`. -/
  pcHigh : UInt32
  /-- One below the high word of `pc_base`. -/
  baseHigh : UInt32

/-- The fields of packed row `k`. -/
def packedRow (lowestAddress : UInt64) (d : PublicData) (k : Nat) : PackedRow :=
  let imm := d.imm.getD k 0
  let pcImm := d.pcImm.getD k 0
  let variant := d.variant.getD k 0
  { valid := flagOf (d.flags.getD k 0) 2, variant, rs1Ra := d.rs1Ra.getD k 0,
    rs2Ra := d.rs2Ra.getD k 0, rdWa := d.rdWa.getD k 0, imm, pcImm,
    access := variant &&& accessMask != 0,
    immAbove := highWordOf imm == highWordOf (0 - 2048 - lowestAddress) + 1,
    pcHigh := highWordOf pcImm, baseHigh := highWordOf d.pcBase - 1 }

/-- Lane `y` of a valid row: lane `y` of the `BitsRow` that `Codec::encode` writes for `rv64i`
(`crates/binary-jolt-arith/src/codec.rs::encode`). Lanes from 207 on are zero. -/
def PackedRow.lane (row : PackedRow) (y : Nat) : Bool :=
  if y < 45 then bitOf row.variant y
  else if y < 76 then bitOf row.rs1Ra (y - 44)
  else if y < 107 then bitOf row.rs2Ra (y - 75)
  else if y < 138 then bitOf row.rdWa (y - 106)
  else if y < 170 then bitOf row.imm (y - 138)
  else if y = 170 then !row.access && bitOf row.imm 31
  else if y = 171 then row.access && row.immAbove
  else if y < 204 then bitOf row.pcImm (y - 172)
  else if y < 207 then row.pcHigh == row.baseHigh + (y - 203).toUInt32
  else false

/-- Bit `y` of the packed public bytecode row `k` (`Protocol.packedSheet`): lane `y` of the row,
zero on an invalid row. -/
def packedBit (lowestAddress : UInt64) (d : PublicData) (k y : Nat) : Bool :=
  let row := packedRow lowestAddress d k
  row.valid && row.lane y

/-! ## Openings -/

section Openings

variable {α : Type} [Add α] [Mul α] [Zero α] [One α] [Inhabited α]

/-- The opening at `u = (p, r)` (`p` the low `m` coordinates) of the table whose entry at
`(q, j)` is bit `q` of `masks[j]`:
$\sum_q \mathrm{eq}(p,q)\sum_{j : \mathrm{masks}_j[q]} \mathrm{eq}(r,j)$, with $2^m$
multiplications and $2^m\cdot 2^{\mathit{logT}}$ additions. A word field is the case `m = 6`. -/
def maskOpening (m : Nat) (masks : Array UInt64) (u : Array α) : α :=
  let eP := eqTable (u.extract 0 m)
  let eR := eqTable (u.extract m u.size)
  sumRange (2 ^ m) fun q => eP[q]! * mleBool eR fun j => bitOf masks[j]! q

/-- The openings of the thirteen fetched fields at a point `u`: a word or mask field on its `m`
selector bits and the `logT` cycle bits, a flag on the cycle bits. `none` for a point of the wrong
length and for every other id. -/
def openFetched (inp : Inputs α) (v : VirtualPolynomial) (u : Array α) : Option α :=
  let masked (m : Nat) (f : FetchedRow → UInt64) : Option α :=
    if u.size = m + inp.logT then some (maskOpening m ((fetchRows inp).map f) u) else none
  let flag (f : FetchedRow → Bool) : Option α :=
    if u.size = inp.logT then some (mleBool (eqTable u) fun j => f (fetchRow inp j)) else none
  match v with
  | .pc => masked 6 (·.pc)
  | .imm => masked 6 (·.imm)
  | .fallThroughPC => masked 6 (·.ft)
  | .pcPlusImm => masked 6 (·.pcImm)
  | .variant => masked 6 (·.variant)
  | .shiftKind => masked 3 (·.shiftKind)
  | .accessKind => masked 4 (·.accessKind)
  | .keyKind => masked 3 (·.keyKind)
  | .branch => flag (·.branch)
  | .store => flag (·.store)
  | .rs1Ra => masked 5 (·.rs1Ra)
  | .rs2Ra => masked 5 (·.rs2Ra)
  | .rdWa => masked 5 (·.rdWa)
  | _ => none

/-- The weighted bytecode table $R_E[k]=\sum_j E(j)\,\mathrm{BcRa}[k,j]$, $2^b$ entries: each
cycle adds its weight into every row of its support, at most $2^b T$ additions. -/
def bytecodeWeighted (inp : Inputs α) (E : Array α) : Array α :=
  let chunks := inp.widths.bytecodeChunks
  (List.range E.size).foldl
    (fun R j => (supportRows inp.committed j chunks).foldl (fun R k => R.modify k (· + E[j]!)) R)
    (Array.replicate (2 ^ inp.widths.logKBytecode) 0)

/-- The combined cycle weight $\sum_e h_e E_e(j)$ of the bytecode address claim, $2^{\mathit{logT}}$
entries, for the folds `h` in Rust's `CycleWeight` order: router $\mathrm{eq}(r_3,j)$, read
$\mathrm{eq}(r_4,j)$, value $\mathrm{eq}(r_5,j)$, entry $[j=0]$ and next
$\mathrm{next}(r_3,j)$ (`crates/binary-jolt-verifier/src/ids/relations.rs::CycleWeight`). The next weight is
the preceding entry of the router table, and zero at cycle 0, as in Rust's `shifted_next_weight`
(`crates/binary-jolt-verifier/src/points.rs::shifted_next_weight`), so the pass costs three `eq`
tables. -/
def claimWeights (inp : Inputs α) (folds : Array α) : Array α :=
  let e₃ := eqTable inp.points.r₃
  let e₄ := eqTable inp.points.r₄
  let e₅ := eqTable inp.points.r₅
  Array.ofFn (n := 2 ^ inp.logT) fun j =>
    folds[0]! * e₃[j.val]! + folds[1]! * e₄[j.val]! + folds[2]! * e₅[j.val]! +
      if j.val = 0 then folds[3]! else folds[4]! * e₃[j.val - 1]!

/-- The `eq` table of each bytecode chunk `(s, w)` on its `w` coordinates of `u`, chunks least
significant first from coordinate `o`: $2^w$ entries per chunk, $\sum_c 2^{w_c}$ in all. -/
def chunkTables (u : Array α) : List (Nat × Nat) → Nat → List (Nat × Nat × Array α)
  | [], _ => []
  | (s, w) :: cs, o => (s, w, eqTable (u.extract o (o + w))) :: chunkTables u cs (o + w)

/-- $\sum_k \mathrm{eq}(u,k)\,\mathrm{BcRa}[k,j]$ at cycle `j`, as the product over the chunks of
$\sum_v \mathrm{eq}(u_c,v)\,e_{c,v}[j]$ (the eq weight of a row factors over its chunk digits). -/
def cycleClaim (c : Committed) (j : Nat) : List (Nat × Nat × Array α) → α
  | [] => 1
  | (s, w, e) :: ts => mleBool e (chunkBit c j s w) * cycleClaim c j ts

/-- $\sum_{j<n} W_j\,\mathrm{cycleClaim}_j$ for weights and chunk tables computed once. -/
def claimSum (c : Committed) (W : Array α) (tables : List (Nat × Nat × Array α)) (n : Nat) :
    α :=
  sumRange n fun j => W[j]! * cycleClaim c j tables

/-- The opening of `bytecodeAddressClaim` at `u` ($b$ coordinates): the extension of
$\sum_e h_e R_{E_e}$ at `u`, which by linearity is
$\sum_j W_j \prod_c \sum_v \mathrm{eq}(u_c,v)\,e_{c,v}[j]$ for the combined cycle weight
$W=\sum_e h_e E_e$. It builds $2^{\mathit{logT}}$ weights and, for the address point, $2^{w_c}$ `eq`
entries per chunk, $\sum_c 2^{w_c}$ in all. `folds` holds the five public bytecode folds $h_e$
in Rust's `CycleWeight` order (router, read, value, entry, next;
`crates/binary-jolt-verifier/src/ids/relations.rs::CycleWeight`); any other length gives `none`, as
`BytecodeReadCycle::new` takes exactly five (`h: [F; 5]`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/bytecode_read_cycle.rs::new`). It also
gives `none` unless $r_3$, $r_4$ and $r_5$ each have `logT` coordinates: Rust's constructor
rejects unequal lengths (`bytecode_read_cycle.rs::new_shared`), and its checked inputs make the
common length `logT`.

A cycle whose chunk indicators select several rows is evaluated as the spec's `BcRa` reads it:
the cycle contributes to every selected row, as `fetchRow` XORs their fields. This is
deliberate; Rust's honest prover rejects such a cycle when it reads the bytecode index
(`MultipleIndicators`, `crates/binary-jolt-prover/src/public_tables.rs::bytecode_index`). -/
def openBytecodeClaim (inp : Inputs α) (folds : Array α) (u : Array α) : Option α :=
  if u.size = inp.widths.logKBytecode ∧ folds.size = 5 ∧ inp.points.r₃.size = inp.logT ∧
      inp.points.r₄.size = inp.logT ∧ inp.points.r₅.size = inp.logT then
    some (claimSum inp.committed (claimWeights inp folds)
      (chunkTables u inp.widths.bytecodeChunks 0) (2 ^ inp.logT))
  else none

/-- The openings of the static bytecode columns at `u` ($b$ coordinates): column `i < 256` of the
packed sheet, as Rust's `packed_columns` sums the `eq` weights of the rows with the bit set
(`crates/binary-jolt-verifier/src/public/bytecode.rs::packed_columns`). `none` for a column past
256, a point of the wrong length and the image columns. -/
def openStatic (inp : Inputs α) (s : StaticPolynomial) (u : Array α) : Option α :=
  match s with
  | .bytecodeColumn i =>
    if i < 256 ∧ u.size = inp.widths.logKBytecode then
      some (mleBool (eqTable u) fun k => packedBit inp.lowestAddress inp.pub k i)
    else none
  | .imageColumn _ => none

/-- `a` with `v` added to entry `y`. -/
def addAt (a : Array α) (y : Nat) (v : α) : Array α := a.modify y (· + v)

/-- `acc` with `w` added to each lane that packed row `k` sets. The row's fields are read once,
an invalid row adds nothing, and a valid row tests lanes 0–206 and adds only at the set ones;
Rust's `packed_columns` visits the set bits of the four encoded words
(`crates/binary-jolt-verifier/src/public/bytecode.rs::packed_columns`). -/
def addRow (lowestAddress : UInt64) (d : PublicData) (k : Nat) (w : α) (acc : Array α) : Array α :=
  let row := packedRow lowestAddress d k
  if row.valid then
    (List.range 207).foldl (fun acc y => if row.lane y then addAt acc y w else acc) acc
  else acc

/-- The 256 lane sums over the rows $q + 2^{lo} r$, $q < 2^{lo}$, each weighted by `eL[q]`. -/
def lowBlock (lowestAddress : UInt64) (d : PublicData) (eL : Array α) (lo r : Nat) : Array α :=
  (List.range (2 ^ lo)).foldl (fun acc q => addRow lowestAddress d (q + 2 ^ lo * r) eL[q]! acc)
    (Array.replicate 256 0)

/-- The 256 lane sums over the rows $k = q + 2^{lo} r$, each weighted by
$e_L[q]\,e_H[r]$: one pass over the $2^{lo+hi}$ rows, with $256\cdot 2^{hi}$ multiplications. -/
def staticColumns (lowestAddress : UInt64) (d : PublicData) (eL eH : Array α) (lo hi : Nat) :
    Array α :=
  (List.range (2 ^ hi)).foldl
    (fun tot r =>
      let blk := lowBlock lowestAddress d eL lo r
      let w := eH[r]!
      (List.range 256).foldl (fun tot y => addAt tot y (w * blk[y]!)) tot)
    (Array.replicate 256 0)

/-- The openings of all 256 static bytecode columns at `u` ($b$ coordinates), entry `i` being
`openStatic` of column `i`. Rust's `packed_columns` builds one `eq` table of $2^b$ entries and
accumulates all lanes in one pass over the packed rows
(`crates/binary-jolt-verifier/src/public/bytecode.rs::packed_columns`). This makes the same pass,
but weights row $q + 2^{lo} r$ by $\mathrm{eq}(u_{[0,lo)},q)\,\mathrm{eq}(u_{[lo,b)},r)$ with
$lo = \lfloor b/2\rfloor$, so it builds two `eq` tables of $2^{lo}$ and $2^{b-lo}$ entries.
`none` for a point of the wrong length. -/
def openStaticAll (inp : Inputs α) (u : Array α) : Option (Array α) :=
  if u.size = inp.widths.logKBytecode then
    let lo := u.size / 2
    some (staticColumns inp.lowestAddress inp.pub (eqTable (u.extract 0 lo))
      (eqTable (u.extract lo u.size)) lo (u.size - lo))
  else none

end Openings

end BinaryJoltQed.Exec
