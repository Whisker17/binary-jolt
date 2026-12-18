import BinaryJoltQed.Spec.Full.Defs.Header
import BinaryJoltQed.Protocol.Tables.Layout

/-!
# Epoch-5 placement, the joint plan and the budget

Epoch 5 separates the reserved geometry from its binding to counts. A capacity `B` reserves the
aligned dyadic spans of `[0, B)`, largest first. The sum-check domain has height `2^⌈log₂ B⌉`, and
its ranks from `B` on are virtual ranks with public values. The occupied ranks `[0, c)` of an
integer type sit below its allocated padding `[c, B)`. The placement depends only on the capacities.
It serves every record count that fits them.

A placement fixes the native read-address layout, the binary pointer and one dyadic rectangle per
segment of the committed table. This module derives the binary and straddle segments, the pointer
charges, the Keccak ports and the Xbigint port tiles from the capacities. It also derives the M
advice and the retained search. `Mirrors` holds the geometry that later slices mirror from Rust. It covers the Xbigint
call pointer, the allocator, the M placement and the BitZ planner. `Mirrors.choosePlacement`
selects the placement as Rust does.

## Main definitions

* `capacitySpans`, `capacityRanges`, `domainHeight`: the dyadic geometry of one capacity.
* `RankRole`, `rankRole`: occupied, padding and virtual ranks.
* `IntegerReservation`, `RecordEntries.reserved`: the M ranks and the capacity header.
* `Rect`, `Rect.validSet`: the dyadic rectangles of the committed table.
* `NativeLayout`, `NativeLayout.default`, `pointerAuxColumns`: the native layouts and the pointer.
* `BinaryFamily`, `BinaryFamily.segments`, `BinaryFamily.cell`: the tiles of a GF or Zbc family.
* `straddleSegments`: the tiles of the straddle families.
* `Mirrors`: the geometry that later slices mirror.
* `Placement`, `Placement.Admitted`, `Mirrors.choosePlacement`: the committed placement.
* `keccakSegments`, `keccakCharges`: the Keccak port geometry.
* `ClassDescriptor`, `classDescriptor`, `bigintClassSegments`: the arithmetic classes.
* `bigintPortSegments`: the Xbigint port tiles.
* `JointPlan`: the BitZ plan of the integer classes.
* `CompilationBound`, `Placement.bound`: the native and resource budget.
-/

namespace BinaryJoltQed.Full

open Bytecode


/-- The exponents of the aligned spans that hold `count` items, widest first: one span per set
bit of `count`. `crates/binary-jolt-arith/src/family/capacity.rs::spans` -/
def capacitySpans (count : ℕ) : List ℕ :=
  ((List.range (bitWidth count)).filter count.testBit).reverse

/-- The start of each span and its exponent: each span starts where the previous one ends.
`crates/binary-jolt-arith/src/family/capacity.rs::ranges` -/
def capacityRanges (count : ℕ) : List (ℕ × ℕ) :=
  ((capacitySpans count).foldl
      (fun (state : ℕ × List (ℕ × ℕ)) log =>
        (state.1 + 2 ^ log, state.2 ++ [(state.1, log)]))
      (0, [])).2

/-- The height `2^⌈log₂ B⌉` of the sum-check domain of a capacity `B`. -/
def domainHeight (capacity : ℕ) : ℕ :=
  2 ^ clog2 capacity

/-- The role of one rank of a record table.
`crates/binary-jolt-arith/src/family/capacity/maps.rs::Live` -/
inductive RankRole
  /-- A rank below the record count, which holds a record. -/
  | live
  /-- An allocated rank at or above the record count and below the reserved ranks. -/
  | padding
  /-- A rank at or above the reserved ranks, with public values and no allocated cell. -/
  | virtual
  deriving DecidableEq, Repr

/-- The role of rank `r` of a table with `live` records in `reserved` allocated ranks. -/
def rankRole (live reserved r : ℕ) : RankRole :=
  if r < live then .live else if r < reserved then .padding else .virtual

/-! ### The M reservation -/

/-- The shared ranks of the M classes. The reservation depends only on the capacities.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement` -/
structure IntegerReservation where
  /-- The capacity of each M class in `MOpcode` order, zero when absent. -/
  capacities : Fin 13 → ℕ
  /-- The advice layout may keep the upper half of a wide record in the word of the low half. The
  first layout allows it. The split fallback does not. -/
  inWord : Bool
  /-- The allocator padded the reserved ranks to a power of two. -/
  padded : Bool

/-- The sum of the M capacities. -/
def IntegerReservation.total (reservation : IntegerReservation) : ℕ :=
  ((List.finRange 13).map reservation.capacities).sum

/-- The physical ranks `R`: the sum of the capacities, rounded up to a power of two when padded.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::new`,
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::padded` -/
def IntegerReservation.ranks (reservation : IntegerReservation) : ℕ :=
  if reservation.padded then 2 ^ clog2 reservation.total else reservation.total

/-- The unified record exponent `⌈log₂ R⌉`.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::log_records` -/
def IntegerReservation.logRecords (reservation : IntegerReservation) : ℕ :=
  clog2 reservation.ranks

/-- The M reservation of the capacities of a header, `none` when no M class is present.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::capacities` -/
def IntegerReservation.ofEntries (entries : RecordEntries) (inWord padded : Bool) :
    Option IntegerReservation :=
  let capacities := fun opcode => entries.capacityOf (.m opcode)
  if ((List.finRange 13).map capacities).sum = 0 then none
  else some { capacities := capacities, inWord := inWord, padded := padded }

/-- The advice width of an M class: its hint bits rounded up to a power of two. The eight
doubleword classes have 64 hint bits and the five word classes 32.
`crates/binary-jolt-arith/src/integer/advice.rs::advice_width`,
`crates/binary-jolt-arith/src/integer/class.rs::IntegerClass::hint_bits` -/
def mAdviceWidth (opcode : Fin 13) : ℕ :=
  if opcode.val < 8 then 64 else 32

/-- The advice widths of the M classes with a positive capacity. -/
def IntegerReservation.widths (reservation : IntegerReservation) : List ℕ :=
  ((List.finRange 13).filter fun opcode => 0 < reservation.capacities opcode).map mAdviceWidth

/-- The narrowest advice width, which every record stores in its shared word. -/
def IntegerReservation.sharedWidth (reservation : IntegerReservation) : ℕ :=
  reservation.widths.foldl min 64

/-- The widest advice width. -/
def IntegerReservation.fullWidth (reservation : IntegerReservation) : ℕ :=
  reservation.widths.foldl max 0

/-- The upper slots: the capacity of the classes wider than the shared width. -/
def IntegerReservation.slots (reservation : IntegerReservation) : ℕ :=
  ((List.finRange 13).map fun opcode =>
    if reservation.sharedWidth < mAdviceWidth opcode then reservation.capacities opcode
    else 0).sum

/-- The exponent of the upper stride: the upper bits rounded up to a power of two. -/
def IntegerReservation.upperLogStride (reservation : IntegerReservation) : ℕ :=
  clog2 (reservation.fullWidth - reservation.sharedWidth)

/-- The upper half shares the word of the low half. The upper stride equals the shared stride,
and the upper slots and the ranks round up to the same power of two. The padding of the ranks
comes later and does not change this choice. -/
def IntegerReservation.upperInWord (reservation : IntegerReservation) : Bool :=
  reservation.inWord && reservation.upperLogStride == Nat.log2 reservation.sharedWidth &&
    clog2 reservation.slots == clog2 reservation.total

/-- The wide records keep their upper cells in separate segments. -/
def IntegerReservation.upperSegments (reservation : IntegerReservation) : Bool :=
  decide (reservation.sharedWidth < reservation.fullWidth) && !reservation.upperInWord

/-- The exponent of the shared word: the shared stride, doubled when the upper half shares it.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::word_log_stride` -/
def IntegerReservation.wordLogStride (reservation : IntegerReservation) : ℕ :=
  Nat.log2 reservation.sharedWidth +
    if decide (reservation.sharedWidth < reservation.fullWidth) && reservation.upperInWord then 1
    else 0

/-- The advice segments. There is one per span of the ranks at the word stride. When the upper
cells are separate, one per span of the upper slots at the upper stride follows.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::segments` -/
def IntegerReservation.adviceSegments (reservation : IntegerReservation) : List ℕ :=
  (capacitySpans reservation.ranks).map (· + reservation.wordLogStride) ++
    if reservation.upperSegments then
      (capacitySpans reservation.slots).map (· + reservation.upperLogStride)
    else []

/-- The segments of a table of `width` columns over `ranks` ranks. There is one per span of the
columns and span of the ranks, column spans outermost and each widest first.
`crates/binary-jolt-arith/src/family/capacity/table.rs::piece_exponents` -/
def pieceExponents (width ranks : ℕ) : List ℕ :=
  (capacitySpans width).flatMap fun column => (capacitySpans ranks).map (column + ·)

/-- The M records in use `L`, the sum of the record counts. They occupy the shared ranks `[0, L)`.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::live` -/
def integerLive (entries : RecordEntries) : ℕ :=
  ((List.finRange 13).map fun opcode => entries.liveCount (.m opcode)).sum

/-- The reserved M records, the sum of the M capacities. The BitZ planner sizes the shared layout
from this sum. `crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_shared` -/
def integerReserved (entries : RecordEntries) : ℕ :=
  ((List.finRange 13).map fun opcode => entries.capacityOf (.m opcode)).sum

/-- The reserved Xbigint records, the sum of the Xbigint capacities.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_bigint_with_frontier` -/
def bigintReserved (entries : RecordEntries) : ℕ :=
  ((List.finRange 10).map fun flavour => entries.capacityOf (.bigint flavour)).sum

/-- The M and Xbigint classes with a positive capacity, which the planner treats as present.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::present_classes` -/
def presentClasses (entries : RecordEntries) : ℕ :=
  ((List.finRange 13).filter fun opcode => 0 < entries.capacityOf (.m opcode)).length +
    ((List.finRange 10).filter fun flavour => 0 < entries.capacityOf (.bigint flavour)).length

/-- The capacity header: each integer count is raised to its capacity. The placement and the plan
read only this header. They therefore depend only on the capacities.
`crates/binary-jolt-verifier/src/statement/bigint.rs::FamilyDescriptor::bigint_capacities` -/
def RecordEntries.reserved (entries : RecordEntries) : RecordEntries :=
  entries.map fun entry => { entry with count := entry.count.map fun _ => entry.capacity }

/-! ### Rectangles of the committed table -/

/-- The largest row exponent of the committed table.
`crates/binary-jolt-arith/src/family/segments.rs::MAX_LOG_ROWS` -/
def maxLogRows : ℕ := 32

/-- A dyadic rectangle: `2^logColumns` columns from `column` by `2^logRows` rows from `row`. The rows
run through the stacked sheets. `crates/binary-jolt-arith/src/family/segments.rs::Rect` -/
structure Rect where
  /-- The first column, inside one sheet. -/
  column : ℕ
  /-- The first row. -/
  row : ℕ
  /-- The column exponent. -/
  logColumns : ℕ
  /-- The row exponent. -/
  logRows : ℕ
  deriving DecidableEq, Repr

/-- The exponent of the number of cells of the rectangle. -/
def Rect.logCells (rect : Rect) : ℕ :=
  rect.logColumns + rect.logRows

/-- The cell `(column, row)` of local index `x`: the low `logColumns` bits pick the column.
`crates/binary-jolt-arith/src/family/segments.rs::Rect::cell` -/
def Rect.cell (rect : Rect) (x : ℕ) : ℕ × ℕ :=
  (rect.column + x % 2 ^ rect.logColumns, rect.row + x / 2 ^ rect.logColumns)

/-- The rectangle is aligned to its size and lies inside one sheet and `2^logRows` rows. Rust
computes `2^logRows` with a checked 64-bit shift, which requires `logRows < 64`. The other checked
shifts and sums then stay below `2^64`.
`crates/binary-jolt-arith/src/family/segments.rs::Rect::fits_in`,
`crates/binary-jolt-arith/src/family/segments.rs::Rect::checked_end` -/
def Rect.fitsIn (logRows : ℕ) (rect : Rect) : Bool :=
  logRows < 64 &&
    rect.column % 2 ^ rect.logColumns == 0 &&
    rect.row % 2 ^ rect.logRows == 0 &&
    rect.column + 2 ^ rect.logColumns ≤ Protocol.Layout.width &&
    rect.row + 2 ^ rect.logRows ≤ 2 ^ logRows

/-- Two rectangles share no cell. -/
def Rect.disjoint (rect other : Rect) : Bool :=
  rect.column + 2 ^ rect.logColumns ≤ other.column ||
    other.column + 2 ^ other.logColumns ≤ rect.column ||
    rect.row + 2 ^ rect.logRows ≤ other.row ||
    other.row + 2 ^ other.logRows ≤ rect.row

/-- No two rectangles of the list share a cell. -/
def Rect.pairwiseDisjoint : List Rect → Bool
  | [] => true
  | rect :: rest => rest.all rect.disjoint && Rect.pairwiseDisjoint rest

/-- The rows fit `maxLogRows`, and the rectangles fit the table and are pairwise disjoint.
`crates/binary-jolt-arith/src/family/segments.rs::Rect::valid_set` -/
def Rect.validSet (logRows : ℕ) (rects : List Rect) : Bool :=
  logRows ≤ maxLogRows && rects.all (Rect.fitsIn logRows) && Rect.pairwiseDisjoint rects

/-- The rectangle avoids the native columns `[0, used)` of the first `2^logT` rows. On a native
layout of one sheet, the allocator starts from the spare columns.
`crates/binary-jolt-arith/src/family/segments.rs::Placement::spare` -/
def Rect.avoidsNative (logT used : ℕ) (rect : Rect) : Bool :=
  2 ^ logT ≤ rect.row || used ≤ rect.column

/-! ### Selection keys -/

/-- The key `a` precedes the key `b` in lexicographic order. Rust compares its selection keys as
tuples. -/
def keyLess : List ℕ → List ℕ → Bool
  | [], [] => false
  | [], _ :: _ => true
  | _ :: _, [] => false
  | a :: as, b :: bs => a < b || (a == b && keyLess as bs)

/-- The first item with the least key, `none` without items. -/
def leastBy {α : Type} (key : α → List ℕ) (items : List α) : Option α :=
  items.foldl
    (fun best item =>
      match best with
      | none => some item
      | some current => if keyLess (key item) (key current) then some item else some current)
    none

/-! ### The native layout -/

/-- The read-address chunk counts of the native layout. Each address splits into balanced digits.
`crates/binary-jolt-arith/src/layout.rs::Layout::with_read_address_counts` -/
structure NativeLayout where
  /-- The number of chunks of a program-table address. -/
  bytecodeChunks : ℕ
  /-- The number of chunks of a RAM address. -/
  ramChunks : ℕ
  deriving DecidableEq, Repr

/-- The balanced digit widths of the two addresses.
`crates/binary-jolt-arith/src/layout.rs::balanced_widths` -/
def NativeLayout.widths (native : NativeLayout) (logKBytecode logKRam : ℕ) :
    Protocol.Layout.ChunkWidths where
  ram := Protocol.Layout.balancedWidths logKRam native.ramChunks
  bytecode := Protocol.Layout.balancedWidths logKBytecode native.bytecodeChunks

/-- The column after the last native read-address chunk.
`crates/binary-jolt-arith/src/layout.rs::Layout::used_columns` -/
def NativeLayout.usedColumns (native : NativeLayout) (logKBytecode logKRam : ℕ) : ℕ :=
  Protocol.Layout.usedColumns (native.widths logKBytecode logKRam)

/-- The exponent of the native sheets: the used columns in sheets, rounded up to a power of two.
`crates/binary-jolt-arith/src/layout.rs::Layout::log_sheets` -/
def NativeLayout.logSheets (native : NativeLayout) (logKBytecode logKRam : ℕ) : ℕ :=
  clog2 ((native.usedColumns logKBytecode logKRam + Protocol.Layout.width - 1) /
    Protocol.Layout.width)

/-- The expanded coefficients of the native digits: `2^w` for each digit of width `w`.
`crates/binary-jolt-verifier/src/admission/bounds.rs::CompilationBound::staged` -/
def NativeLayout.coefficientEntries (native : NativeLayout) (logKBytecode logKRam : ℕ) : ℕ :=
  let widths := native.widths logKBytecode logKRam
  ((widths.bytecode ++ widths.ram).map (2 ^ ·)).sum

/-- The stored indicator columns of the native digits: `2^w - 1` for each digit of width `w`.
`crates/binary-jolt-arith/src/layout.rs::Chunk::indicators` -/
def NativeLayout.indicators (native : NativeLayout) (logKBytecode logKRam : ℕ) : ℕ :=
  let widths := native.widths logKBytecode logKRam
  ((widths.bytecode ++ widths.ram).map Protocol.Layout.indicators).sum

/-- `MAX_LOG_SHEETS`, the largest native sheet exponent. `Layout::from_widths` rejects a layout
with more sheets. `crates/binary-jolt-arith/src/layout.rs::MAX_LOG_SHEETS` -/
def maxLogSheets : ℕ := 1

/-- `MAX_CHUNK_BITS`, the widest digit of the default layout.
`crates/binary-jolt-arith/src/layout.rs::MAX_CHUNK_BITS` -/
def maxChunkBits : ℕ := 5

/-- A layout accepts `count` chunks for an address of `bits` bits. The count is positive and at
most `bits` and `maxChunks`. Each digit is at most `maxExecutionChunkBits` wide.
`crates/binary-jolt-arith/src/layout.rs::Layout::with_read_address_counts` -/
def chunkCountAdmitted (bits count : ℕ) : Bool :=
  0 < count && count ≤ bits && count ≤ maxChunks && bits ≤ count * maxExecutionChunkBits

/-- The search range of a retained placement: from `⌈bits/5⌉` to `min(bits, 12)`. The binary
pointer digits and both address layouts use it.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::PointerLayout::balanced_for_trace` -/
def searchedCount (bits count : ℕ) : Bool :=
  0 < bits && (bits + 4) / 5 ≤ count && count ≤ min bits maxChunks

/-- The chunk counts of one address that the retained search tries, in increasing order.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::RetainedChoices::choose` -/
def searchedCounts (bits : ℕ) : List ℕ :=
  (List.range (min bits maxChunks + 1)).filter (searchedCount bits)

/-- The indicator columns of `count` balanced digits over `bits` bits. It is `none` when the count
is outside `[1, min(bits, maxChunks)]` or a digit is wider than `maxChunkBits`.
`crates/binary-jolt-arith/src/layout.rs::chunk_count_candidates` -/
def defaultColumns (bits count : ℕ) : Option ℕ :=
  if count = 0 ∨ bits < count ∨ maxChunks < count ∨ count * maxChunkBits < bits then none
  else
    let digit := 2 ^ (bits / count)
    some (count * (digit - 1) + bits % count * digit)

/-- `MAX_LOG_K_RAM`, the largest RAM word-address exponent.
`crates/binary-jolt-arith/src/layout.rs::MAX_LOG_K_RAM` -/
def maxLogKRam : ℕ := 32

/-- The exponents pass the exponent checks of `Layout::check_domain`: the program-table exponent is
in `[1, maxLogBytecode]` and the RAM exponent in `[1, maxLogKRam]`. The lowest-address checks of the
same function are `KeyFits.aligned` and `KeyFits.aperture`.
`crates/binary-jolt-arith/src/layout.rs::Layout::check_domain` -/
def layoutExponentsAdmitted (logKBytecode logKRam : ℕ) : Bool :=
  0 < logKBytecode && logKBytecode ≤ maxLogBytecode && 0 < logKRam && logKRam ≤ maxLogKRam

/-- The native layout that `Layout::new` selects, `none` where it fails. It is `none` when the
exponents fail `layoutExponentsAdmitted`. Otherwise it runs the chunk-count selection: the least key
`(bc + ram, max(bc, ram), columns, ram)` among the counts whose columns fit one sheet beside the
fixed columns. `crates/binary-jolt-arith/src/layout.rs::Layout::check_domain`,
`crates/binary-jolt-arith/src/layout.rs::chunk_counts` -/
def NativeLayout.default (logKBytecode logKRam : ℕ) : Option NativeLayout :=
  if !layoutExponentsAdmitted logKBytecode logKRam then none else
  let candidates := (List.range (min maxChunks logKBytecode)).flatMap fun i =>
    (List.range (min maxChunks logKRam)).filterMap fun j =>
      match defaultColumns logKBytecode (i + 1), defaultColumns logKRam (j + 1) with
      | some bytecode, some ram =>
        if Protocol.Layout.fixedColumns + bytecode + ram ≤ Protocol.Layout.width then
          some ([i + j + 2, max (i + 1) (j + 1), bytecode + ram, j + 1],
            { bytecodeChunks := i + 1
              ramChunks := j + 1 : NativeLayout })
        else none
      | _, _ => none
  (leastBy Prod.fst candidates).map Prod.snd

/-! ### The budget -/

/-- The compiled resources of a header.
`crates/binary-jolt-verifier/src/admission/bounds.rs::CompilationBound` -/
structure CompilationBound where
  /-- The tiles. -/
  tiles : ℕ
  /-- The expanded coefficients. -/
  coefficientEntries : ℕ
  /-- The pointer-read entries. -/
  pointerReadEntries : ℕ
  deriving DecidableEq, Repr

/-- The charges of one pointer or port beside the native digits.
`crates/binary-jolt-verifier/src/admission/bounds.rs::CompilationBound::staged` -/
structure PortCharges where
  /-- The expanded coefficients. -/
  coefficientEntries : ℕ
  /-- The pointer-read entries. -/
  pointerReadEntries : ℕ
  deriving DecidableEq, Repr

/-- The sum of two charges. -/
def PortCharges.add (charges other : PortCharges) : PortCharges where
  coefficientEntries := charges.coefficientEntries + other.coefficientEntries
  pointerReadEntries := charges.pointerReadEntries + other.pointerReadEntries

/-! ### The pointers -/

/-- `a` rounded up to a multiple of a positive `m`. -/
def roundUp (a m : ℕ) : ℕ :=
  (a + m - 1) / m * m

/-- `PointerLayout::balanced` accepts `count` digits over `bits` bits: `0 < bits < 64`,
`0 < count ≤ bits` and `bits ≤ 5 · count`.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::PointerLayout::balanced` -/
def pointerDomain (bits count : ℕ) : Bool :=
  0 < bits && bits < 64 && 0 < count && count ≤ bits && bits ≤ maxChunkBits * count

/-- The auxiliary columns of a binary pointer of `count` balanced digits over `bits` cycle bits.
Three flag columns come first. The widest digit starts at the next multiple of its size. A
narrower digit fills the gap after the flags when it fits. The total rounds up to a power of two.
`PointerLayout::balanced` fails outside `pointerDomain`, where this value has no meaning. Every
digit count of a placement comes from `pointerDigitCounts`, which lies inside the domain.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::PointerLayout::balanced` -/
def pointerAuxColumns (bits count : ℕ) : ℕ :=
  let widths := Protocol.Layout.balancedWidths bits count
  let start := roundUp 3 (2 ^ widths.headD 0)
  let place := fun (state : ℕ × ℕ) (width : ℕ) =>
    let gap := roundUp state.1 (2 ^ width)
    if gap + 2 ^ width ≤ start then (gap + 2 ^ width, state.2) else (state.1, state.2 + 2 ^ width)
  2 ^ clog2 (widths.foldl place (3, start)).2

/-- The digit counts of the binary pointer that the retained search tries, in increasing order.
`balanced_for_trace` skips a count outside `pointerDomain`.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::PointerLayout::balanced_for_trace` -/
def pointerDigitCounts (logT : ℕ) : List ℕ :=
  (List.range (min logT maxChunks + 1)).filter fun digits =>
    pointerDomain logT digits && searchedCount logT digits

/-- `MAX_CHUNK_BITS` of the record and affine pointers, the widest chunk that a table window reads.
The native layout and the binary pointer search keep the narrower `maxChunkBits`.
`crates/binary-jolt-arith/src/family/pointer.rs::MAX_CHUNK_BITS` -/
def maxPointerChunkBits : ℕ := 12

/-- The digit widths of the record pointer of `count` balanced chunks over `logT` cycle bits,
`none` where `Pointer::balanced` fails. It needs `logT ≤ logTMax`, `0 < count ≤ logT` and digits of
at most `maxPointerChunkBits` bits.
`crates/binary-jolt-arith/src/family/pointer.rs::Pointer::balanced` -/
def balancedPointer (logT count : ℕ) : Option (List ℕ) :=
  let widths := Protocol.Layout.balancedWidths logT count
  if logT ≤ logTMax && 0 < count && count ≤ logT && widths.all (· ≤ maxPointerChunkBits) then
    some widths
  else none

/-- The committed indicator columns of a pointer per record: `2^w - 1` for each digit of width
`w`. `crates/binary-jolt-arith/src/family/pointer.rs::Pointer::committed_bits` -/
def pointerCommittedBits (widths : List ℕ) : ℕ :=
  (widths.map fun width => 2 ^ width - 1).sum

/-- The charges of the M pointer of digit widths `widths`. It has `E = Σ 2^w` expanded entries,
and each entry is read `2(3d + 2)` times for `d` digits.
`crates/binary-jolt-verifier/src/admission/bounds.rs::CompilationBound::add_pointer` -/
def integerPointerCharges (widths : List ℕ) : PortCharges :=
  let entries := (widths.map (2 ^ ·)).sum
  { coefficientEntries := entries
    pointerReadEntries := 2 * (3 * widths.length + 2) * entries }

/-! ### Binary families -/

/-- One retained binary family, Xgf128 or Zbc, with its exact capacity.
`crates/binary-jolt-verifier/src/statement.rs::BinaryFamily` -/
structure BinaryFamily where
  /-- The family is Xgf128, else Zbc. -/
  gf : Bool
  /-- The capacity of the family's record type. -/
  capacity : ℕ
  deriving DecidableEq, Repr

/-- The record type of the family. -/
def BinaryFamily.type (family : BinaryFamily) : RecordType :=
  if family.gf then .gfMultiply else .carrylessMultiply

/-- The present binary families of the entries, Xgf128 before Zbc, as `RetainedShape::new` lists
them. `crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::RetainedShape::new` -/
def binaryFamilies (entries : RecordEntries) : List BinaryFamily :=
  [true, false].filterMap fun gf =>
    (entries.get (if gf then .gfMultiply else .carrylessMultiply)).map fun entry =>
      { gf := gf
        capacity := entry.capacity }

/-- The logical group widths: `[256, 128, 64, aux]` for Xgf128 and `[256, aux]` for Zbc.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::BinaryRecordShape::group_widths` -/
def BinaryFamily.groupWidths (family : BinaryFamily) (aux : ℕ) : List ℕ :=
  if family.gf then [256, 128, 64, aux] else [256, aux]

/-- The segment exponents: for each group of width `w` and each span `2^s` of the capacity, the
segment `log₂ w + s`. Groups come first, then spans.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::BinaryRecordShape::segment_exponents` -/
def BinaryFamily.segments (family : BinaryFamily) (aux : ℕ) : List ℕ :=
  (family.groupWidths aux).flatMap fun width =>
    (capacitySpans family.capacity).map (Nat.log2 width + ·)

/-- The segments of the present binary families selected by `gf`. -/
def binarySegments (entries : RecordEntries) (aux : ℕ) (gf : Bool) : List ℕ :=
  ((binaryFamilies entries).filter (·.gf == gf)).flatMap (·.segments aux)

/-- The committed cell of logical column `column` of group `group` for record `record`. The
record lies in span `i` of the capacity. Rectangle `group · k + i` holds the span, where `k` is
the number of spans. Local index `(record - start) · w + column` picks the cell.
`crates/binary-jolt-prover/src/stages/link/binary.rs::BinaryRecordTable::write`,
`crates/binary-jolt-arith/src/family/segments.rs::Rect::cell` -/
def BinaryFamily.cell (family : BinaryFamily) (aux : ℕ) (rects : List Rect)
    (group column record : ℕ) : Option (ℕ × ℕ) := do
  let width ← (family.groupWidths aux)[group]?
  let ranges := capacityRanges family.capacity
  let index ← ranges.findIdx? fun range => range.1 ≤ record && record < range.1 + 2 ^ range.2
  let range ← ranges[index]?
  let rect ← rects[group * ranges.length + index]?
  if column < width then some (rect.cell ((record - range.1) * width + column)) else none

/-- The pointer charges of one binary family with a pointer of `d` digits and `aux` columns. Each
column is read `3p + 2(d + 1) + 4` times, where a GF family reads `p = 2d` digits and a Zbc family
`p = d`. Each balanced digit has a mirror. The three flag columns and one scratch vector add 4.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::BinaryRecordShape::pointer_expansion_entries` -/
def BinaryFamily.pointerCharges (family : BinaryFamily) (logT digits : ℕ) : PortCharges :=
  let aux := pointerAuxColumns logT digits
  let pointerReads := digits * (if family.gf then 2 else 1)
  { coefficientEntries := aux
    pointerReadEntries := aux * (3 * pointerReads + 2 * (digits + 1) + 3 + 1) }

/-! ### Keccak partitions and straddle families -/

/-- The present Keccak partitions with their capacities, short before sponge. -/
def keccakPartitions (entries : RecordEntries) : List (Bool × ℕ) :=
  [false, true].filterMap fun sponge =>
    (entries.get (.keccak sponge)).map fun entry => (sponge, entry.capacity)

/-- The stored indicator cells of an affine pointer with digit widths `widths`: `2^w - 1` per
digit. It is `none` where `PointerLayout::affine_digits` fails: a width outside
`[1, maxPointerChunkBits]`, or a total width of zero or at least 64.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::PointerLayout::affine_digits` -/
def affineCells (widths : List ℕ) : Option ℕ :=
  if widths.all (fun width => 0 < width && width ≤ maxPointerChunkBits) && 0 < widths.sum &&
      widths.sum < 64 then
    some (pointerCommittedBits widths)
  else none

/-- The auxiliary columns of an affine pointer with `cells` indicator cells: the three flag columns
and the cells, rounded up to a power of two.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::PointerLayout::aux_columns` -/
def affineColumns (cells : ℕ) : ℕ :=
  2 ^ clog2 (3 + cells)

/-- The ports of a Keccak partition: three for the short partition and two for the sponge
partition. Each port of the full flavour holds one word count.
`crates/binary-jolt-arith/src/keccak.rs::KeccakPartition::ports` -/
def keccakPorts (sponge : Bool) : ℕ :=
  if sponge then 2 else 3

/-- The words that the writing port of a Keccak partition writes. The sponge partition writes 25
state lanes and the short partition a 4-word digest.
`crates/binary-jolt-arith/src/keccak.rs::KeccakPartition::writer` -/
def keccakWritten (sponge : Bool) : ℕ :=
  if sponge then 25 else 4

/-- The lane exponent of every port of a Keccak partition. It is `log₂` of the port's word counts
rounded up to a power of two. That is 32 words for the sponge partition and 4 for the short one.
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs::FamilyLowering::capacity` -/
def keccakLaneBits (sponge : Bool) : ℕ :=
  if sponge then 5 else 2

/-- The digit widths of the Keccak cycle pointer: `⌈logT/5⌉` balanced digits.
`crates/binary-jolt-verifier/src/stages/link/keccak_port/shape.rs::KeccakPortShape::for_height` -/
def keccakCycleWidths (logT : ℕ) : Option (List ℕ) :=
  balancedPointer logT ((logT + 4) / 5)

/-- A Keccak partition accepts the capacity: it is positive and its last rank fits 32 bits.
`crates/binary-jolt-verifier/src/stages/link/keccak_port/shape.rs::KeccakPortShape::for_height` -/
def keccakCapacityAdmitted (capacity : ℕ) : Bool :=
  0 < capacity && bitWidth (capacity - 1) ≤ 32

/-- The segments of the Keccak partition `sponge` of capacity `capacity` over RAM digits
`ramWidths`. Each piece expands over the spans of the capacity. The pieces are the 25 checkpoint
lanes in words, the cycle pointer cells and the base cells of each port. The flag and the written
lanes in words follow. It is `none` where Rust rejects the shape.
`crates/binary-jolt-verifier/src/stages/link/keccak_port/shape.rs::KeccakPortShape::exponents` -/
def keccakSegments (sponge : Bool) (capacity logT : ℕ) (ramWidths : List ℕ) :
    Option (List ℕ) := do
  guard (keccakCapacityAdmitted capacity)
  let cycle ← keccakCycleWidths logT >>= affineCells
  let base ← affineCells ramWidths
  let expand := fun (width : ℕ) => (capacitySpans capacity).map (width + ·)
  let words := fun (lanes : ℕ) => (capacitySpans lanes).flatMap fun log => expand (6 + log)
  let pointer := fun (cells : ℕ) => (capacitySpans cells).flatMap expand
  some (words 25 ++ pointer cycle ++
    (List.replicate (keccakPorts sponge) (pointer base)).flatten ++ expand 1 ++
    words (keccakWritten sponge))

/-- The charges of the Keccak partition `sponge`, `none` where `keccakSegments` is. Both flavours of
the partition are active. The
cycle pointer adds `(5c + p + 3 + l·c + 2)` reads per auxiliary column, for `c` digits, `p`
padding blocks and `l` late factors. Each port adds `(h + 2(h + q + 6d) + 3)` reads per base
column, for `d` base digits, head `h` and certificate `q`.
`crates/binary-jolt-verifier/src/admission/bounds.rs::CompilationBound::add_keccak_partition`,
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan::of_configuration` -/
def keccakCharges (cfg : Configuration) (sponge : Bool) (capacity logT : ℕ)
    (ramWidths : List ℕ) : Option PortCharges := do
  guard (keccakCapacityAdmitted capacity)
  let cycle ← keccakCycleWidths logT
  let cycleCells ← affineCells cycle
  let baseCells ← affineCells ramWidths
  let padding := (capacitySpans cycleCells).length * (capacitySpans capacity).length
  let late := if cfg.xbigint then 5 else 4
  let cycleReads :=
    (5 * cycle.length + padding + 3 + late * cycle.length + 2) * affineColumns cycleCells
  let chunks := ramWidths.length
  let laneBits := keccakLaneBits sponge
  let head := if laneBits ≠ 0 ∧ 1 < chunks then 4 * (chunks - 1) else chunks
  let starts := (List.range chunks).map fun i => (ramWidths.take i).sum
  let direct := (starts.filter (· < laneBits)).length
  let portReads := head + (direct + chunks + 1) + 6 * chunks
  let ports := keccakPorts sponge
  some
    { coefficientEntries := (cycle.map (2 ^ ·)).sum + ports * (ramWidths.map (2 ^ ·)).sum
      pointerReadEntries :=
        cycleReads + ports * ((head + 2 * portReads + 3) * affineColumns baseCells) }

/-- The digit widths of a straddle pointer over `bits` bits: `⌈bits/4⌉` balanced digits.
`crates/binary-jolt-verifier/src/statement/straddle.rs::segments` -/
def straddleDigits (bits : ℕ) : List ℕ :=
  Protocol.Layout.balancedWidths bits ((bits + 3) / 4)

/-- The block exponents of the digits, low digit first and `w - 1` down to 0 within a digit of
width `w`. `crates/binary-jolt-arith/src/straddle/geometry.rs::blocks` -/
def straddleBlocks (digits : List ℕ) : List ℕ :=
  digits.flatMap fun width => (List.range width).reverse

/-- The exponent offsets of the segments of a straddle family over a span. The old words come
first (`6 + log₂ 2`), then the stored source word (6) of a store. One flag (0) follows per access
pair, 26 for loads and 11 for stores. The cycle pointer blocks and the RAM base blocks come last.
`crates/binary-jolt-arith/src/straddle/geometry.rs::Family::segments`,
`crates/binary-jolt-arith/src/straddle/geometry.rs::Segment::log_size`,
`crates/binary-jolt-arith/src/straddle.rs::LOAD_PAIRS`,
`crates/binary-jolt-arith/src/straddle.rs::STORE_PAIRS` -/
def straddleOffsets (store : Bool) (logT logKRam : ℕ) : List ℕ :=
  [7] ++ (if store then [6] else []) ++ List.replicate (if store then 11 else 26) 0 ++
    straddleBlocks (straddleDigits logT) ++ straddleBlocks (straddleDigits logKRam)

/-- The segments of the present straddle families, loads before stores. Each segment of a family
expands over the spans of its capacity, segment-major.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::RetainedShape::new` -/
def straddleSegments (logT logKRam : ℕ) (entries : RecordEntries) : List ℕ :=
  [false, true].flatMap fun store =>
    match entries.get (if store then .straddleStore else .straddleLoad) with
    | none => []
    | some entry =>
      (straddleOffsets store logT logKRam).flatMap fun offset =>
        (capacitySpans entry.capacity).map (· + offset)

/-- Some present family needs retained rectangles: Xgf128, Zbc, Keccak or a straddle family.
`crates/binary-jolt-verifier/src/statement.rs::FamilyDescriptor::with_retained_layout` -/
def retained (entries : RecordEntries) : Bool :=
  entries.any fun entry =>
    entry.type.family == .gfMultiply || entry.type.family == .carrylessMultiply ||
      entry.type.family == .keccak || entry.type.family == .straddleLoad ||
      entry.type.family == .straddleStore

/-! ### The placement -/

/-- The committed placement of a header.
`crates/binary-jolt-verifier/src/statement.rs::FamilyDescriptor`,
`crates/binary-jolt-arith/src/family/segments.rs::Placement` -/
structure Placement where
  /-- The selected native layout. -/
  native : NativeLayout
  /-- The original native layout of the retained search, before the M or Xbigint placement. The
  final segments use the digits of `native`. -/
  searched : NativeLayout
  /-- The digit count of the binary pointer, `none` without retained families. -/
  pointerDigits : Option ℕ
  /-- The exponent of the committed sheets. The table has `2^(logT + logSheets)` rows. -/
  logSheets : ℕ
  /-- The shared M ranks, `none` without M capacities. -/
  integer : Option IntegerReservation
  /-- The digit widths of the M pointer, `none` without an M pointer. -/
  integerPointer : Option (List ℕ)
  /-- The segments of the M advice and pointer, which the M placement selects. -/
  integerSegments : List ℕ
  /-- One rectangle per retained segment: Xgf128, Keccak, Zbc, then straddle. -/
  rects : List Rect
  /-- One rectangle per M segment. -/
  integerRects : List Rect
  /-- One rectangle per Xbigint class segment, the classes in ordinal order. -/
  classRects : List Rect

/-! ### The joint plan -/

/-- One level of the BitZ exponent schedule: `2^n` bits in `2^r` rows.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::Level` -/
structure JointLevel where
  /-- The bit exponent of the level. -/
  n : ℕ
  /-- The row exponent of the level. -/
  r : ℕ
  /-- The last level, which has no continuation. -/
  terminal : Bool
  deriving DecidableEq, Repr

/-- How the plan obtains its prime.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource` -/
inductive PrimeSource
  /-- The fixed prime `q0(rMax)`, with no sampler. -/
  | fixed (rMax q0 witness : ℕ)
  /-- A prime sampled from `[low, high)`, with a projection grind of `projectionGrind` bits. -/
  | sampled (rMax eighths low high projectionGrind : ℕ)
  deriving DecidableEq, Repr

/-- The part of a class that a rectangle holds.
`crates/binary-jolt-verifier/src/bitz/plan/layout.rs::Part` -/
inductive JointPart
  /-- All logical bits of the class, padded to a power of two. -/
  | whole
  /-- The columns of set bit `j` of the class width. -/
  | bit (j : ℕ)
  deriving DecidableEq, Repr

/-- One rectangle of the BitZ bit cube: `size` logical bits at an offset that `size` divides.
`class` indexes the 23 arithmetic classes, the 13 M classes first.
`crates/binary-jolt-verifier/src/bitz/plan/layout.rs::Rectangle` -/
structure JointRectangle where
  /-- The arithmetic class. -/
  «class» : Fin 23
  /-- The part of the class. -/
  part : JointPart
  /-- The number of logical bits. -/
  size : ℕ
  /-- The first logical bit. -/
  offset : ℕ
  deriving DecidableEq, Repr

/-- The selected BitZ plan of the M and Xbigint classes. The planner mirror runs it, and the
schedule reads its sizes. `crates/binary-jolt-verifier/src/bitz/plan/mod.rs::BitzPlan` -/
structure JointPlan where
  /-- The exponent of the bit cube. -/
  logN : ℕ
  /-- The rectangles of the per-class layout, empty for the shared layout. -/
  rectangles : List JointRectangle
  /-- The record exponent of the selected layout. -/
  logRecords : ℕ
  /-- The largest defect `D` over the classes. -/
  defectBits : ℕ
  /-- The rows over `F_q`. -/
  fqRows : ℕ
  /-- The joint draw carries guards. -/
  guards : Bool
  /-- The prime source. -/
  prime : PrimeSource
  /-- The exponent levels in verifier order. -/
  levels : List JointLevel
  /-- The rate exponent of the auxiliary oracle, `none` for one level. -/
  auxiliaryRate : Option ℕ
  /-- The largest pointer chunk count over the present families. -/
  pointerChunks : Option ℕ
  /-- The committed advice and pointer bits over all reserved records. -/
  committedBits : ℕ
  /-- The common row width exponent of a shared-record layout. -/
  sharedWidth : Option ℕ
  deriving DecidableEq, Repr

/-! ### The class catalogue -/

/-- The pinned catalogue values of one arithmetic class.
`crates/binary-jolt-verifier/src/bitz/plan/catalog.rs::ClassDescriptor` -/
structure ClassDescriptor where
  /-- The logical bits of one record. -/
  logicalBits : ℕ
  /-- The committed advice bits of one record, the class's hint bits. -/
  adviceBits : ℕ
  /-- The defect bound `D_c`. -/
  defectBits : ℕ
  /-- The rows over `F_q` per class. -/
  fqRows : ℕ
  deriving DecidableEq, Repr

/-- The catalogue row of an M class in `MOpcode` order: MUL, MULH, MULHSU, MULHU, DIV, DIVU, REM,
REMU, MULW, DIVW, DIVUW, REMW and REMUW.
`crates/binary-jolt-verifier/src/bitz/plan/catalog.rs::IntegerClass::descriptor` -/
def mDescriptor (opcode : Fin 13) : ClassDescriptor :=
  match opcode.val with
  | 0 | 1 | 2 | 3 => ⟨256, 64, 128, 1⟩
  | 4 => ⟨258, 64, 128, 4⟩
  | 5 | 7 => ⟨257, 64, 128, 2⟩
  | 6 => ⟨320, 64, 128, 4⟩
  | 8 => ⟨128, 32, 64, 1⟩
  | 9 => ⟨130, 32, 64, 4⟩
  | 10 | 12 => ⟨129, 32, 64, 2⟩
  | _ => ⟨160, 32, 64, 4⟩

/-- The catalogue row of an Xbigint class in flavour order. The even flavours multiply modulo a
256-bit modulus and the odd flavours invert. The descriptor's advice bits equal the class's hint
bits. `crates/binary-jolt-verifier/src/bitz/plan/catalog.rs::IntegerClass::descriptor`,
`crates/binary-jolt-verifier/src/bitz/plan/catalog.rs::IntegerClass::BIGINT_WIRE` -/
def bigintDescriptor (flavour : Fin 10) : ClassDescriptor :=
  if flavour.val % 2 = 0 then ⟨3 * 256 + 513, 513, 513, 2⟩ else ⟨4 * 256, 512, 512, 2⟩

/-- The descriptor of an arithmetic class, the 13 M classes first. -/
def classDescriptor (c : Fin 23) : ClassDescriptor :=
  if h : c.val < 13 then mDescriptor ⟨c.val, h⟩ else bigintDescriptor ⟨c.val - 13, by omega⟩

/-- The record type of an arithmetic class. -/
def classType (c : Fin 23) : RecordType :=
  if h : c.val < 13 then .m ⟨c.val, h⟩ else .bigint ⟨c.val - 13, by omega⟩

/-- The advice and pointer segments of an Xbigint class of positive capacity, before its port
tiles. The advice columns split into dyadic blocks, and so do the committed bits of the call
pointer of digit widths `pointer`. Each block expands over the spans of the capacity.
`crates/binary-jolt-verifier/src/statement/bigint.rs::ClassShape::append`,
`crates/binary-jolt-verifier/src/bitz/bigint/pointer.rs::BigintPointer::blocks_for` -/
def bigintClassSegments (flavour : Fin 10) (capacity : ℕ) (pointer : List ℕ) : List ℕ :=
  pieceExponents (bigintDescriptor flavour).adviceBits capacity ++
    pieceExponents (pointerCommittedBits pointer) capacity

/-- The port tiles of an Xbigint class of positive capacity over RAM digits `ramWidths`. Each RAM
base has one block per indicator block of the digits, each expanded over the capacity spans. The
increment of the written port follows, with 4 words in lanes of exponent 2. A MULMOD class has
three ports and an INVMOD class two.
`crates/binary-jolt-verifier/src/statement/bigint/ports.rs::PortShape::append`,
`crates/binary-jolt-arith/src/family/unified_layout.rs::prefix_segments`,
`crates/binary-jolt-xbigint/src/lib.rs::BigintFlavour::ports` -/
def bigintPortSegments (flavour : Fin 10) (capacity : ℕ) (ramWidths : List ℕ) : List ℕ :=
  let ports := if flavour.val % 2 = 0 then 3 else 2
  let base := (straddleBlocks ramWidths).flatMap fun block =>
    (capacitySpans capacity).map (block + ·)
  (List.replicate ports base).flatten ++ (capacitySpans capacity).map (6 + 2 + ·)

/-! ### The geometry mirrors -/

/-- The geometry that Rust computes and that later work mirrors as executable Lean. Every function
reads capacities and exponents only. The placement mirror covers the Xbigint call pointer, the
allocator and the M placement. The planner mirror covers the BitZ planner. `Choices` in
`Spec/Full/Defs/Index.lean` states what each mirror must satisfy.
`crates/binary-jolt-verifier/src/statement.rs::FamilyDescriptor` -/
structure Mirrors where
  /-- The digit widths of the Xbigint call pointer over `logT`.
  `crates/binary-jolt-verifier/src/bitz/bigint/pointer.rs::BigintPointer::geometry` -/
  bigintPointerWidths : ℕ → List ℕ
  /-- The allocator. For a configuration, a native layout, `logKBytecode`, `logKRam`, `logT` and
  segments, it returns the committed sheet exponent and one rectangle per segment, in segment
  order. It is `none` where Rust fails.
  `crates/binary-jolt-arith/src/family/segments.rs::Site::place` -/
  allocate : Configuration → NativeLayout → ℕ → ℕ → ℕ → List ℕ → Option (ℕ × List Rect)
  /-- The M and Xbigint placement over the retained placement, for a configuration, `logT`,
  `logKRam`, `logKBytecode` and the capacity header. It places the retained segments again with
  the integer segments and may select another native layout.
  `crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::with_integer_capacities`,
  `crates/binary-jolt-verifier/src/statement/bigint.rs::FamilyDescriptor::place_classes` -/
  placeIntegers : Configuration → ℕ → ℕ → ℕ → RecordEntries → Placement → Option Placement
  /-- The BitZ plan for a configuration, `logT` and the capacity header, before the admitted M
  pointer replaces its estimate. An inner `none` means that no class has a capacity.
  `crates/binary-jolt-verifier/src/admission/descriptor/joint.rs::RegistrationDescriptor::joint_shape` -/
  plan : Configuration → ℕ → RecordEntries → Option (Option JointPlan)

/-- The segments of the present Keccak partitions on the native digits `widths`, short before
sponge. It is `none` where a partition shape fails.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::RetainedShape::new` -/
def keccakSegmentsOn (logT : ℕ) (widths : Protocol.Layout.ChunkWidths)
    (entries : RecordEntries) : Option (List ℕ) :=
  (keccakPartitions entries).foldlM
    (fun segments partition =>
      (keccakSegments partition.1 partition.2 logT widths.ram).map (segments ++ ·))
    []

/-- The retained segments on a native layout with `aux` pointer columns, in the order of
`RetainedShape::new`: Xgf128, Keccak, Zbc, then straddle.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::RetainedShape::new` -/
def retainedSegmentsOn (logT logKRam logKBytecode : ℕ)
    (entries : RecordEntries) (native : NativeLayout) (aux : ℕ) : Option (List ℕ) := do
  let keccak ← keccakSegmentsOn logT (native.widths logKBytecode logKRam) entries
  some (binarySegments entries aux true ++ keccak ++ binarySegments entries aux false ++
    straddleSegments logT logKRam entries)

/-! ### Derived geometry of a placement -/

/-- The row exponent of the committed table. -/
def Placement.logRows (placement : Placement) (logT : ℕ) : ℕ :=
  logT + placement.logSheets

/-- The auxiliary columns of the binary pointer, zero without a pointer. -/
def Placement.aux (placement : Placement) (logT : ℕ) : ℕ :=
  (placement.pointerDigits.map (pointerAuxColumns logT)).getD 0

/-- The digit widths of the selected native layout. -/
def Placement.widths (placement : Placement) (logKBytecode logKRam : ℕ) :
    Protocol.Layout.ChunkWidths :=
  placement.native.widths logKBytecode logKRam

/-- The retained segments of the placement on the selected native layout. The M placement may
select another layout than the retained search. Rust then rebuilds the Keccak segments on it.
`crates/binary-jolt-verifier/src/statement/keccak.rs::KeccakPortFamily::place_selected` -/
def Placement.retainedSegments (placement : Placement) (logT logKRam logKBytecode : ℕ)
    (entries : RecordEntries) : Option (List ℕ) :=
  retainedSegmentsOn logT logKRam logKBytecode entries placement.native (placement.aux logT)

/-- The segments of the Xbigint classes with a positive capacity, in ordinal order. Each class has
its advice and pointer segments, then its port tiles on the selected native layout.
`crates/binary-jolt-verifier/src/statement/bigint.rs::FamilyDescriptor::place_classes`,
`crates/binary-jolt-verifier/src/statement/bigint/ports.rs::ClassTiles::placed` -/
def Placement.classSegments (placement : Placement) (mirrors : Mirrors)
    (logT logKRam logKBytecode : ℕ) (entries : RecordEntries) : List ℕ :=
  (List.finRange 10).flatMap fun flavour =>
    let capacity := entries.capacityOf (.bigint flavour)
    if capacity = 0 then []
    else bigintClassSegments flavour capacity (mirrors.bigintPointerWidths logT) ++
      bigintPortSegments flavour capacity (placement.widths logKBytecode logKRam).ram

/-- Every rectangle of the placement in the order of the committed rectangle list. The retained
prefix comes first, then the Xbigint classes, then the M advice and pointer.
`crates/binary-jolt-verifier/src/statement/bigint.rs::FamilyDescriptor::place_classes`,
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::families` -/
def Placement.allRects (placement : Placement) : List Rect :=
  placement.rects ++ placement.classRects ++ placement.integerRects

/-- The binary family `gf` of the entries and its run of `rects` in segment order. It is `none`
when the family is absent or the run is incomplete.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::RetainedShape::place` -/
def Placement.binaryRects (placement : Placement) (logT logKRam logKBytecode : ℕ)
    (entries : RecordEntries) (gf : Bool) : Option (BinaryFamily × List Rect) := do
  let family ← (binaryFamilies entries).find? (·.gf == gf)
  let keccak ← keccakSegmentsOn logT (placement.widths logKBytecode logKRam) entries
  let aux := placement.aux logT
  let start := if gf then 0 else (binarySegments entries aux true).length + keccak.length
  let count := (family.segments aux).length
  let rects := (placement.rects.drop start).take count
  guard (rects.length = count)
  some (family, rects)

/-- The committed cell of a binary record column of the family `gf`.
`crates/binary-jolt-prover/src/stages/link/binary.rs::BinaryRecordTable::write`,
`crates/binary-jolt-arith/src/family/segments.rs::Rect::cell` -/
def Placement.binaryCell (placement : Placement) (logT logKRam logKBytecode : ℕ)
    (entries : RecordEntries) (gf : Bool) (group column record : ℕ) : Option (ℕ × ℕ) := do
  let (family, rects) ← placement.binaryRects logT logKRam logKBytecode entries gf
  family.cell (placement.aux logT) rects group column record

/-- The pointer and port charges: each binary family, the M pointer and each Keccak partition on
the selected native layout. It is `none` where a Keccak shape fails.
`crates/binary-jolt-verifier/src/admission/bounds.rs::CompilationBound::staged` -/
def Placement.charges (placement : Placement) (cfg : Configuration)
    (logT logKRam logKBytecode : ℕ) (entries : RecordEntries) : Option PortCharges := do
  let binary :=
    match placement.pointerDigits with
    | some digits => (binaryFamilies entries).map (·.pointerCharges logT digits)
    | none => []
  let integer := (placement.integerPointer.map integerPointerCharges).toList
  let keccak ← (keccakPartitions entries).mapM fun partition =>
    keccakCharges cfg partition.1 partition.2 logT (placement.widths logKBytecode logKRam).ram
  some ((binary ++ integer ++ keccak).foldl PortCharges.add
    { coefficientEntries := 0
      pointerReadEntries := 0 })

/-- The resources of a placement. The tiles count the rectangles. The coefficients add the native
digits to the charges. `crates/binary-jolt-verifier/src/admission/bounds.rs::CompilationBound::staged` -/
def Placement.bound (placement : Placement) (cfg : Configuration)
    (logT logKRam logKBytecode : ℕ) (entries : RecordEntries) : Option CompilationBound := do
  let charges ← placement.charges cfg logT logKRam logKBytecode entries
  some
    { tiles := placement.allRects.length
      coefficientEntries :=
        placement.native.coefficientEntries logKBytecode logKRam + charges.coefficientEntries
      pointerReadEntries := charges.pointerReadEntries }

/-- The placement is a valid placement of the capacities. `Mirrors.choosePlacement` selects one.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::RetainedShape::new`,
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::place` -/
structure Placement.Admitted (mirrors : Mirrors) (logT logKRam logKBytecode : ℕ)
    (entries : RecordEntries) (placement : Placement) : Prop where
  /-- The M reservation is that of the capacities, with some advice choice and padding. -/
  integer : ∃ inWord padded, placement.integer = IntegerReservation.ofEntries entries inWord padded
  /-- There is an M pointer exactly when some M capacity is positive. `AdviceLayout::new` then
  finds a positive reservation, and `RecordPlacement::place` builds the pointer. -/
  integerPointer : placement.integerPointer.isSome = placement.integer.isSome
  /-- The M pointer is a balanced record pointer over the trace bits. -/
  integerPointerWidths : ∀ widths ∈ placement.integerPointer,
    ∃ count, balancedPointer logT count = some widths
  /-- The M segments are the advice segments of the reservation, then the pointer cells over the
  ranks. Without M capacities there are none.
  `crates/binary-jolt-arith/src/family/unified_layout.rs::Choice::variable` -/
  integerSegments : placement.integerSegments =
    match placement.integer, placement.integerPointer with
    | some reservation, some widths =>
      reservation.adviceSegments ++ pieceExponents (pointerCommittedBits widths) reservation.ranks
    | _, _ => []
  /-- Each address of the selected layout has an admitted number of chunks. -/
  nativeCounts : chunkCountAdmitted logKBytecode placement.native.bytecodeChunks = true ∧
    chunkCountAdmitted logKRam placement.native.ramChunks = true
  /-- The selected layout has at most `2^maxLogSheets` sheets. -/
  nativeSheets : placement.native.logSheets logKBytecode logKRam ≤ maxLogSheets
  /-- A retained search keeps its layout in one sheet, within the searched counts. -/
  searched : retained entries = true →
    placement.searched.logSheets logKBytecode logKRam = 0 ∧
      searchedCount logKBytecode placement.searched.bytecodeChunks = true ∧
      searchedCount logKRam placement.searched.ramChunks = true ∧
      chunkCountAdmitted logKBytecode placement.searched.bytecodeChunks = true ∧
      chunkCountAdmitted logKRam placement.searched.ramChunks = true
  /-- A retained placement has a binary pointer with a searched digit count, and only it does. -/
  pointer : (retained entries = true → ∃ d ∈ pointerDigitCounts logT,
      placement.pointerDigits = some d) ∧
    (retained entries = false → placement.pointerDigits = none)
  /-- The committed sheets hold the native sheets. -/
  sheets : placement.native.logSheets logKBytecode logKRam ≤ placement.logSheets
  /-- Each retained rectangle has the size of its segment on the selected layout, in order. -/
  rects : placement.retainedSegments logT logKRam logKBytecode entries =
    some (placement.rects.map Rect.logCells)
  /-- Each M rectangle has the size of its M segment. -/
  integerRects : placement.integerRects.map Rect.logCells = placement.integerSegments
  /-- Each Xbigint rectangle has the size of its class segment. -/
  classRects : placement.classRects.map Rect.logCells =
    placement.classSegments mirrors logT logKRam logKBytecode entries
  /-- All rectangles fit the committed table and share no cell. -/
  validSet : Rect.validSet (placement.logRows logT) placement.allRects = true
  /-- On a native layout of one sheet, no rectangle meets the native columns. -/
  avoidsNative : placement.native.logSheets logKBytecode logKRam = 0 →
    placement.allRects.all
      (Rect.avoidsNative logT (placement.native.usedColumns logKBytecode logKRam)) = true

/-! ### Selection of the placement -/

/-- The retained search. It tries each layout of searched chunk counts in one sheet. For each
layout it tries each searched pointer digit count, or only the first without a binary family. It allocates the
retained segments and keeps the least key
`(committed sheets, bc + ram, max(bc, ram), indicators, ram, d)`. Without Keccak, a failed shape
fails the search. With Keccak, it skips the layout. Rust also skips candidates whose lower bound
on the committed sheets cannot beat the best key, which does not change the selection.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::RetainedChoices::choose` -/
def Mirrors.selectRetained (mirrors : Mirrors) (cfg : Configuration) (logT logKRam logKBytecode : ℕ)
    (entries : RecordEntries) : Option Placement := do
  let hasKeccak := !(keccakPartitions entries).isEmpty
  let digitCounts :=
    if (binaryFamilies entries).isEmpty then (pointerDigitCounts logT).take 1
    else pointerDigitCounts logT
  let layouts := (searchedCounts logKBytecode).flatMap fun bytecode =>
    (searchedCounts logKRam).filterMap fun ram =>
      let native : NativeLayout :=
        { bytecodeChunks := bytecode
          ramChunks := ram }
      if chunkCountAdmitted logKBytecode bytecode && chunkCountAdmitted logKRam ram &&
          native.logSheets logKBytecode logKRam == 0 then some native
      else none
  let candidate := fun (native : NativeLayout) (digits : ℕ) (rects : List Rect)
      (logSheets : ℕ) =>
    ([logSheets,
        native.bytecodeChunks + native.ramChunks,
        max native.bytecodeChunks native.ramChunks,
        native.indicators logKBytecode logKRam,
        native.ramChunks,
        digits],
      ({ native := native
         searched := native
         pointerDigits := some digits
         logSheets := logSheets
         integer := none
         integerPointer := none
         integerSegments := []
         rects := rects
         integerRects := []
         classRects := [] } : Placement))
  let candidates ← layouts.foldlM
    (fun found native => digitCounts.foldlM
      (fun found digits =>
        match retainedSegmentsOn logT logKRam logKBytecode entries native
            (pointerAuxColumns logT digits) with
        | none => if hasKeccak then some found else none
        | some segments =>
          if maxLogRows < logT then some found
          else
            match mirrors.allocate cfg native logKBytecode logKRam logT segments with
            | none => some found
            | some (logSheets, rects) => some (found ++ [candidate native digits rects logSheets]))
      found)
    []
  (leastBy Prod.fst candidates).map Prod.snd

/-- The placement of a header without retained families: the default layout, no pointer and no
segments. `crates/binary-jolt-verifier/src/statement.rs::FamilyDescriptor::with_retained_layout` -/
def Mirrors.placeEmpty (mirrors : Mirrors) (cfg : Configuration) (logT logKRam logKBytecode : ℕ) :
    Option Placement := do
  let native ← NativeLayout.default logKBytecode logKRam
  guard (logT + native.logSheets logKBytecode logKRam ≤ maxLogRows)
  let (logSheets, rects) ← mirrors.allocate cfg native logKBytecode logKRam logT []
  some
    { native := native
      searched := native
      pointerDigits := none
      logSheets := logSheets
      integer := none
      integerPointer := none
      integerSegments := []
      rects := rects
      integerRects := []
      classRects := [] }

/-- The placement before the M and Xbigint segments: the retained search when a retained family
is present, else the empty placement.
`crates/binary-jolt-verifier/src/statement.rs::FamilyDescriptor::with_retained_layout` -/
def Mirrors.placeRetained (mirrors : Mirrors) (cfg : Configuration) (logT logKRam logKBytecode : ℕ)
    (entries : RecordEntries) : Option Placement :=
  if retained entries then mirrors.selectRetained cfg logT logKRam logKBytecode entries
  else mirrors.placeEmpty cfg logT logKRam logKBytecode

/-- The placement that Rust selects for the capacity header. The default layout must exist. The
retained search runs when a retained family is present. A configuration with M or Xbigint then
places the integer segments over the result.
`crates/binary-jolt-verifier/src/statement.rs::FamilyDescriptor::with_retained_layout`,
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::with_integer_capacities` -/
def Mirrors.choosePlacement (mirrors : Mirrors) (cfg : Configuration)
    (logT logKRam logKBytecode : ℕ) (entries : RecordEntries) : Option Placement := do
  guard (NativeLayout.default logKBytecode logKRam).isSome
  let base ← mirrors.placeRetained cfg logT logKRam logKBytecode entries
  if cfg.m || cfg.xbigint then mirrors.placeIntegers cfg logT logKRam logKBytecode entries base
  else some base

end BinaryJoltQed.Full
