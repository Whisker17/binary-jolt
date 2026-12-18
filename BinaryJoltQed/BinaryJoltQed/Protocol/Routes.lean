import BinaryJoltQed.Bytecode.Table
import BinaryJoltQed.Lane.Table
import BinaryJoltQed.Protocol.Tables
import BinaryJoltQed.Protocol.Routes.Entry

/-!
# Lane route tensors

The route tensor of the one-lane relation (`Tables.RouteTensor`), built from the decode table
the way Rust's `Builder::collect(RouteDomain::Lane)` builds it (`public/routes/builder.rs::collect`,
`public/routes/lane.rs::lane_rails`, `public/routes/lane.rs::lane_compare`) for the RV64I
configuration.

The builder toggles entries `(column, source, selector)` per router: each wire of a form adds
one toggle, and a toggle made twice cancels. Rust collects the toggles and keeps the entries of
odd multiplicity (`cancel_even_runs` in `public/routes.rs::cancel_even_runs`). Here `canonical`
sorts the toggles and cancels equal pairs in the same way, and `laneRoute` reads an entry as set
when it lies in `canonical`. Rust stores the result compressed, as
runs and as a template whose lowest-address and RAM-address wires are substituted per layout
(`public/routes/template.rs`, `lane_routes.bin`). That compression is not modelled here.

Source indices follow `Tables.source`: the Variant router reads word `n` at `64n + bit` (Inc is
word 8), committed column `y` at `512 + y` and the constant at 768; the other routers read word
`n` of their source list at `64n + bit`. Selector indices follow `Tables.select` (Rust
`Builder::selector`, factors packed in `source_factors` order).

Where Rust's `Builder::wire` returns an error, the builder here adds no toggle. One case is a
source the router does not read, which no RV64I form has. The other is a committed column from
256 on (`SourceList::committed_source`, `public/routes/source_list.rs::committed_source`), which
Rust reaches only on a layout whose chunks overflow the first sheet of 256 columns; Rust then has no
lane route tensor, and `laneRoute` matches Rust only on the layouts where `RouteTensors::lane`
succeeds. The Rust comparison in `Tests/Protocol/Routes.lean` checks `canonical` at the sample
layouts.
-/

namespace BinaryJoltQed.Protocol.Routes

open BinaryJoltQed.Bytecode
open Layout (ChunkWidths)
open Tables (LaneRouter RouteTensor)

/-! ## Wires -/

/-- One contribution `output[out] += source[bit]` (Rust `Wire`). -/
structure Wire where
  out : Nat
  source : Source
  bit : Nat
  deriving DecidableEq, Repr

/-- The wires of a term: bit `src + i` (or `src` for a fill) into output `dst + i` for
`i < len` (Rust `Term::wires`). -/
def termWires (t : Term) : List Wire :=
  (List.range t.len).map fun i => ⟨t.dst + i, t.source, t.src + if t.fill then 0 else i⟩

/-- The wires of a form, term by term. -/
def formWires (f : Form) : List Wire := f.flatMap termWires

/-! ## Source indices -/

/-- The layout data the Variant router's sources depend on: the read-address chunk widths and
the lowest RAM address (Rust `Layout::lowest_address`). -/
structure Context where
  widths : ChunkWidths
  lowestAddress : Nat

/-- The constant source of the Variant router (Rust `VARIANT_ONE_SOURCE`). -/
def variantOne : Nat := 768

/-- The Variant source of committed column `y` (Rust `VARIANT_BITS_SOURCE + y`). -/
def committedSource (y : Nat) : Nat := 512 + y

/-- The Variant router's word of a source, in its source list Rs1, Rs2, RdPre, Imm, FT, PCImm,
PC, NextPC, Inc (Rust `source_words_for(Router::Variant, _)`). -/
def variantWord : Source → Option Nat
  | .Rs1Value => some 0
  | .Rs2Value => some 1
  | .RdPreValue => some 2
  | .Imm => some 3
  | .FallThroughPC => some 4
  | .PCPlusImm => some 5
  | .PC => some 6
  | .NextPC => some 7
  | .Inc => some 8
  | _ => none

/-- The Variant sources of the stored indicators that sum to digit bit `i` of the chunk of `k`
bits starting at column `s`: the columns `s + d - 1` of the digits `1 ≤ d < 2^k` with bit `i`
set (Rust `indicator_columns`, `Chunk::digit_bit_mask`). -/
def indicatorSources (s k i : Nat) : List Nat :=
  ((List.range (Layout.indicators k)).filter fun j => (j + 1).testBit i ∧ s + j < 256).map
    fun j => committedSource (s + j)

/-- The RAM chunk `(start, width)` and its digit bit that hold RAM address bit `bit ≥ 3`, the
word address bit `bit - 3`; `none` above the RAM exponent (Rust `ram_address_digit`). -/
def ramAddressDigit (widths : ChunkWidths) (bit : Nat) : Option ((Nat × Nat) × Nat) :=
  go 3 (Layout.ramChunks widths)
where
  go (low : Nat) : List (Nat × Nat) → Option ((Nat × Nat) × Nat)
    | [] => none
    | (s, k) :: cs => if low ≤ bit ∧ bit < low + k then some ((s, k), bit - low) else go (low + k) cs

/-- `Variant::is_store` checks whether the variant's access kind is a store. It takes one line
lookup and a constant-time match on the optional access kind. -/
def isStore (v : Variant) : Bool :=
  match v.line.access.bind (·.kind) with
  | some .SB | some .SH | some .SW | some .SD => true
  | _ => false

/-- Every RV64I store binds its value
(`crates/binary-jolt-arith/src/variant.rs::Variant::binds_store_value`). It takes one `isStore`
call. -/
def bindsStoreValue (v : Variant) : Bool := isStore v

/-- The Variant sources that one wire of source `src` and bit `bit` toggles under variant `v`
(Rust `Builder::wire` for `Router::Variant`). `RdWriteValue` expands to RdPre and, off stores,
Inc (`Variant::rd_write_sources`); `Pos` and `RamAddress` bits expand to indicator columns. -/
def variantSources (ctx : Context) (v : Variant) (src : Source) (bit : Nat) : List Nat :=
  match src with
  | .RdWriteValue => (64 * 2 + bit) :: if isStore v then [] else [64 * 8 + bit]
  | .LowestAddress => if ctx.lowestAddress.testBit bit then [variantOne] else []
  | .One => if bit = 0 then [variantOne] else []
  | .KeysDiffer => if bit = 0 then [committedSource Layout.keysDifferColumn] else []
  | .ShouldBranch => if bit = 0 then [committedSource Layout.shouldBranchColumn] else []
  | .JalrLowBit => if bit = 0 then [committedSource Layout.jalrLowBitColumn] else []
  | .Pos =>
      if bit < 3 then indicatorSources (Layout.posChunkStart 0) 3 bit
      else if bit < 6 then indicatorSources (Layout.posChunkStart 1) 3 (bit - 3) else []
  | .RamAddress =>
      if bit < 3 then indicatorSources (Layout.posChunkStart 0) 3 bit
      else match ramAddressDigit ctx.widths bit with
        | some ((s, k), d) => indicatorSources s k d
        | none => []
  | src => match variantWord src with
    | some n => [64 * n + bit]
    | none => []

/-- The word of a source in the source list of a router other than Variant: Shift [Rs2],
Memory [RamRead, RdPre], Compare [Rs1, Rs2, Imm, One], Branch [FT, PCImm] (Rust
`source_words_for`, RV64I). -/
def routerWord : LaneRouter → Source → Option Nat
  | .shift, .Rs2Value => some 0
  | .memory, .RamReadValue => some 0
  | .memory, .RdPreValue => some 1
  | .compare, .Rs1Value => some 0
  | .compare, .Rs2Value => some 1
  | .compare, .Imm => some 2
  | .compare, .One => some 3
  | .branch, .FallThroughPC => some 0
  | .branch, .PCPlusImm => some 1
  | _, _ => none

/-- The sources that one wire toggles in router `r` (Rust `Builder::wire`). Outside the
Variant router a wire reads one word bit, and the constant only at bit 0. -/
def sources (ctx : Context) (r : LaneRouter) (v : Variant) (src : Source) (bit : Nat) :
    List Nat :=
  match r with
  | .variant => variantSources ctx v src bit
  | r => match routerWord r src with
    | some n => if src = .One ∧ bit ≠ 0 then [] else [64 * n + bit]
    | none => []

/-! ## The builder -/

/-- The toggles of one wire into column `column` under selector `h`. -/
def wire (ctx : Context) (r : LaneRouter) (column h : Nat) (v : Variant) (w : Wire) : List Entry :=
  (sources ctx r v w.source w.bit).map fun s => ⟨column, s, h⟩

/-- The toggles of a form placed from column `base` (Rust `Builder::form`). -/
def form (ctx : Context) (r : LaneRouter) (base h : Nat) (v : Variant) (f : Form) :
    List Entry :=
  (formWires f).flatMap fun w => wire ctx r (base + w.out) h v w

/-- The lane blocks LaneA, LaneB, LaneC and the residual blocks RdRes, RamRes and NextPCRes
start at `64 * q` for `q = 1, …, 6` (Rust `LaneBlock::start`, `Residuals` of
`RouteDomain::Lane`). -/
def laneA : Nat := 64
def laneB : Nat := 128
def laneC : Nat := 192
def rdResidual : Nat := 256
def ramResidual : Nat := 320
def nextPCResidual : Nat := 384

/-- `CarryStep` from block start `base`: each wire at its own row below 63 and at the row above
it, with row 0's wires also at row 63 (Rust `Builder::carry_step`). -/
def carryStep (ctx : Context) (base h : Nat) (v : Variant) (forms : List Form) : List Entry :=
  (forms.flatMap formWires).flatMap fun w =>
    (if w.out < 63 then wire ctx .variant (base + w.out) h v w else []) ++
    (if 0 < w.out then wire ctx .variant (base - 1 + w.out) h v w else []) ++
    (if w.out = 0 then wire ctx .variant (base + 63) h v w else [])

/-- `LessThan` (column 0): the bit-0 wires of the compare line's form (Rust
`Builder::less_than`). -/
def lessThan (ctx : Context) (h : Nat) (v : Variant) (f : Form) : List Entry :=
  ((formWires f).filter (·.out = 0)).flatMap (wire ctx .variant Lane.lessThanColumn h v)

/-- The rails of a line in the one-lane relation (Rust `Builder::lane_rails`). -/
def laneRails (ctx : Context) (h : Nat) (v : Variant) : Rails → List Entry
  | .none => []
  | .adder left right sum =>
      (([right, sum].flatMap formWires).filter (·.out < 63)).flatMap
          (fun w => wire ctx .variant (laneA + w.out) h v w) ++
        form ctx .variant laneB h v left ++ form ctx .variant laneB h v sum ++
        carryStep ctx laneC h v [left, right, sum]
  | .and left right out =>
      form ctx .variant laneA h v left ++ form ctx .variant laneB h v right ++
        form ctx .variant laneC h v out
  | .compare keys lt =>
      form ctx .variant laneC h v keys.keys.1 ++ form ctx .variant laneC h v keys.keys.2 ++
        (List.range 64).flatMap
          (fun row => wire ctx .variant (laneA + row) h v ⟨0, .KeysDiffer, 0⟩) ++
        lessThan ctx h v lt

/-- The Variant router's toggles for variant `v` at selector index `h`: the control constant,
the rails, the control form, the destination, next-PC and (for stores that bind it) RAM
residuals, and the expected forms (the loop body of Rust `Builder::collect`). -/
def variantToggles (ctx : Context) (v : Variant) (h : Nat) : List Entry :=
  let line := v.lineFor .rv64i
  ⟨Lane.controlResidualColumn, variantOne, h⟩ :: laneRails ctx h v line.rails ++
    form ctx .variant Lane.controlResidualColumn h v line.control ++
    (List.range 64).flatMap (fun bit =>
      wire ctx .variant (rdResidual + bit) h v ⟨0, .RdWriteValue, bit⟩ ++
      wire ctx .variant (nextPCResidual + bit) h v ⟨0, .NextPC, bit⟩ ++
      if bindsStoreValue v then wire ctx .variant (ramResidual + bit) h v ⟨0, .Inc, bit⟩ else []) ++
    form ctx .variant rdResidual h v line.rdExpected ++
    form ctx .variant nextPCResidual h v line.nextPcExpected

/-- The shift kinds of the RV64I variants, each once. -/
def shiftKinds : List ShiftKind :=
  ShiftKind.all.filter fun k => Configuration.rv64i.variants.any fun v => v.line.shift.map (·.kind) == some k

/-- The comparison-key kinds of the RV64I variants, each once (Rust `Variant::key_kind`). -/
def keyKinds : List KeyKind :=
  KeyKind.all.filter fun k => Configuration.rv64i.variants.any fun v =>
    match v.line.rails with
    | .compare keys _ => keys == k
    | _ => false

/-- The Shift router's toggles: for each shift kind and position, the kind's shift form into
RdRes under the selector `pos + 64 · kind` (Rust `Builder::shift`). -/
def shiftToggles (ctx : Context) : List Entry :=
  shiftKinds.flatMap fun k => (List.range 64).flatMap fun pos =>
    form ctx .shift rdResidual (pos + 64 * ShiftKind.all.idxOf k) .NOOP
      ((shiftFormTable k).getD pos [])

/-- The Memory router's toggles: for each access kind and byte position, the load form into
RdRes and the store form into RamRes under the selector `pos + 8 · index` (Rust
`Builder::memory`, RV64I). -/
def memoryToggles (ctx : Context) : List Entry :=
  Configuration.rv64i.accessKinds.flatMap fun k => (List.range 8).flatMap fun pos =>
    let h := pos + 8 * Configuration.rv64i.accessKinds.idxOf k
    form ctx .memory rdResidual h .NOOP ((loadFormForTable .rv64i k).getD pos []) ++
      form ctx .memory ramResidual h .NOOP ((storeFormTable k).getD pos [])

/-- The Compare router's toggles for key kind `k` at position `pos`, under the selector
`pos + 64 · kind`: the right key's bit `pos` into RightKeyBit, both keys' bits below `pos` into
LaneB, and the constant at LaneB row `pos` (the loop body of Rust `Builder::lane_compare`). -/
def compareBlock (ctx : Context) (k : KeyKind) (pos : Nat) : List Entry :=
  ((formWires k.keys.2).filter (·.out = pos)).flatMap
      (wire ctx .compare Lane.rightKeyBitColumn (pos + 64 * KeyKind.all.idxOf k) .NOOP) ++
    ((formWires k.keys.1 ++ formWires k.keys.2).filter (·.out < pos)).flatMap
      (fun w => wire ctx .compare (laneB + w.out) (pos + 64 * KeyKind.all.idxOf k) .NOOP w) ++
    [⟨laneB + pos, 64 * 3, pos + 64 * KeyKind.all.idxOf k⟩]

/-- The Compare router's toggles: the compare blocks of every key kind and position (Rust
`Builder::lane_compare`). -/
def compareToggles (ctx : Context) : List Entry :=
  keyKinds.flatMap fun k => (List.range 64).flatMap fun pos => compareBlock ctx k pos

/-- The toggles of router `r` (Rust `Builder::collect(RouteDomain::Lane)`). The Variant router
uses each RV64I variant's dense selector index; the Branch router places `branchForm` into
NextPCRes under its single selector. -/
def laneToggles (ctx : Context) : LaneRouter → List Entry
  | .variant => Configuration.rv64i.variants.zipIdx.flatMap fun (v, h) => variantToggles ctx v h
  | .shift => shiftToggles ctx
  | .memory => memoryToggles ctx
  | .compare => compareToggles ctx
  | .branch => form ctx .branch nextPCResidual 0 .NOOP branchForm

/-- The code of an entry, `(column · 2^10 + source) · 2^9 + selector`, injective on the index
ranges of `Tables.RouteTensor` and ordered as Rust orders `RouteEntry`. -/
def Entry.code (e : Entry) : Nat := (e.column * 1024 + e.source) * 512 + e.selector

/-- Whether an entry of router `r` lies in the index ranges of `Tables.RouteTensor`, where
`laneRoute` can read it. -/
def Entry.inRange (r : LaneRouter) (e : Entry) : Bool :=
  e.column < 448 && e.source < 2 ^ r.sourceBits && e.selector < 2 ^ r.selectBits

/-- Removes adjacent equal pairs from a sorted list: a run of `k` equal entries leaves one entry
when `k` is odd and none when it is even. -/
def cancelPairs (es : List Entry) : List Entry :=
  (es.foldl (fun acc e => match acc with
    | a :: rest => if a = e then rest else e :: acc
    | [] => [e]) []).reverse

/-- The entries of router `r` that its toggles set an odd number of times, sorted by code (Rust
`cancel_even_runs`, `public/routes.rs::cancel_even_runs`). -/
def canonical (ctx : Context) (r : LaneRouter) : List Entry :=
  cancelPairs ((laneToggles ctx r).mergeSort fun a b => a.code ≤ b.code)

/-- The lane route tensor of the layout with chunk widths `widths` and lowest RAM address
`lowestAddress`: an entry is set when it lies in `canonical` (Rust `RouteTensors::lane`). -/
def laneRoute (widths : ChunkWidths) (lowestAddress : Nat) : RouteTensor := fun r c s h =>
  (canonical ⟨widths, lowestAddress⟩ r).contains ⟨c.val, s.val, h.val⟩

/-! ## Fingerprint

A 128-bit fingerprint of an entry list, used to compare `canonical` with Rust's entries without
writing the entries out: two XOR sums over the entries, of the SplitMix64 mix of each code and
of the mix of the code XORed with a fixed constant. -/

/-- The SplitMix64 finalizer. -/
def mix (x : UInt64) : UInt64 :=
  let x := (x ^^^ (x >>> 30)) * 0xbf58476d1ce4e5b9
  let x := (x ^^^ (x >>> 27)) * 0x94d049bb133111eb
  x ^^^ (x >>> 31)


/-- The fingerprint of a list of entries: the XOR of the mixes of the codes, and the XOR of the
mixes of the codes XORed with a fixed constant. -/
def fingerprint (es : List Entry) : UInt64 × UInt64 :=
  es.foldl (fun (a, b) e =>
    let c := e.code.toUInt64
    (a ^^^ mix c, b ^^^ mix (c ^^^ 0x9e3779b97f4a7c15))) (0, 0)

end BinaryJoltQed.Protocol.Routes
