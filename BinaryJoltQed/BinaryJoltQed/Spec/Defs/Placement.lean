import BinaryJoltQed.Piop.Integer.Records.Defs.Record
import BinaryJoltQed.Piop.Straddle.Defs.Family
import BinaryJoltQed.Spec.Defs.Domain

/-!
# Placement of the committed records

The verifier chooses balanced native addresses, places the straddle tables and then, for
reserved M capacities, selects the addresses again together with the record pointer.

## Main definitions

* `IntegerPlacement` describes the advice words, upper cells, ranks and pointer digits.
* `Placement` lists the rectangles in segment order, including the straddle prefix.
* `selectedPlacement` computes the placement from the header's capacities and the bytecode
  exponent.

## Main results

`Spec/Statements.lean` states admission of the recomputed placement for a smaller header.
-/

namespace BinaryJoltQed.Spec

open Bytecode Verifier Protocol Tables
open Layout (ChunkWidths)

/-! ### The placement -/

/-- The largest exponent of the committed table's rows, `MAX_LOG_ROWS`.
`crates/binary-jolt-arith/src/family/segments.rs::MAX_LOG_ROWS` -/
def maxLogRows : ℕ := 32

/-- A dyadic rectangle of the committed table: $2^{\mathrm{logColumns}}$ columns from `column`
and $2^{\mathrm{logRows}}$ rows from `row`, where the rows run through the stacked sheets.
`crates/binary-jolt-arith/src/family/segments.rs::Rect` -/
structure Rect where
  /-- The first column. -/
  column : ℕ
  /-- The first row. -/
  row : ℕ
  /-- The column exponent. -/
  logColumns : ℕ
  /-- The row exponent. -/
  logRows : ℕ
  deriving DecidableEq, Repr

/-- The exponent of the number of cells of the rectangle. -/
def Rect.logCells (rect : Rect) : ℕ := rect.logColumns + rect.logRows

/-- The rectangle is aligned to its size and lies inside the 256 columns and $2^{\mathrm{logRows}}$
rows of the committed table. -/
def Rect.Inside (logRows : ℕ) (rect : Rect) : Prop :=
  rect.logColumns ≤ 8 ∧ rect.column % 2 ^ rect.logColumns = 0 ∧
    rect.row % 2 ^ rect.logRows = 0 ∧ rect.column + 2 ^ rect.logColumns ≤ Layout.width ∧
    rect.row + 2 ^ rect.logRows ≤ 2 ^ logRows

instance (logRows : ℕ) (rect : Rect) : Decidable (rect.Inside logRows) := by
  unfold Rect.Inside; infer_instance

/-- Two rectangles share no cell. -/
def Rect.Disjoint (rect rect' : Rect) : Prop :=
  rect.column + 2 ^ rect.logColumns ≤ rect'.column ∨
    rect'.column + 2 ^ rect'.logColumns ≤ rect.column ∨
    rect.row + 2 ^ rect.logRows ≤ rect'.row ∨ rect'.row + 2 ^ rect'.logRows ≤ rect.row

instance : DecidableRel Rect.Disjoint := fun rect rect' => by
  unfold Rect.Disjoint; infer_instance

/-- The M part of a placement: the reserved capacities, the advice width and the number of
pointer chunks. Capacities, not the header's active counts, fix every M segment.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement` -/
structure IntegerPlacement where
  /-- The exponent of the shared advice stride, before interleaving. -/
  adviceWidth : ℕ
  /-- The number $d$ of chunks of a record pointer.
  `crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::pointer` -/
  pointerChunks : ℕ
  /-- The number of ranks with cells, including any dead ranks the placement retains. -/
  ranks : ℕ
  /-- The reserved slot count and the stride exponent of a separate upper segment, if present.
  `crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::upper_ranks` -/
  upper : Option (ℕ × ℕ)
  /-- Whether wide records interleave their two halves in one word. -/
  inWord : Bool
  /-- The reserved records of each M class in catalog order.
  `crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::capacities` -/
  capacities : List ℕ
  deriving DecidableEq, Repr

/-- A placement of the families into the committed table: the chunk counts of program and RAM
addresses, the committed-sheet exponent, the M part when the header reserves M records, and one
rectangle per family segment.
`crates/binary-jolt-arith/src/family/segments.rs::Placement` -/
structure Placement where
  /-- The number of chunks of a program-table address. -/
  bytecodeChunks : ℕ
  /-- The number of chunks of a RAM address. -/
  ramChunks : ℕ
  /-- The committed-sheet exponent $g$: the table has $2^{t+g}$ rows. -/
  logSheets : ℕ
  /-- The M part. -/
  integer : Option IntegerPlacement
  /-- The rectangles of the family segments. -/
  rects : List Rect
  deriving DecidableEq, Repr

/-- The reserved record count of an M class, zero without an M part.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::capacities` -/
def Placement.integerCapacity (placement : Placement) (mClass : Fin mClassCount) : ℕ :=
  (placement.integer.map fun integer => integer.capacities.getD mClass 0).getD 0

/-- The chunk widths of a placement, balanced over its chunk counts.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::RetainedChoices::choose` -/
def Placement.widths (placement : Placement) (logKBytecode logKRam : ℕ) : ChunkWidths where
  ram := Layout.balancedWidths logKRam placement.ramChunks
  bytecode := Layout.balancedWidths logKBytecode placement.bytecodeChunks

/-- The balanced digits of a straddle cycle or RAM address.
`crates/binary-jolt-verifier/src/statement/straddle.rs::segments` -/
def straddleWidths (bits : ℕ) : List ℕ :=
  Layout.balancedWidths bits ((bits + 3) / 4)

/-- The port family whose flag catalogue supplies the straddle segments.
`crates/binary-jolt-arith/src/straddle.rs::Family::pairs` -/
def StraddleFamily.port : StraddleFamily → Piop.Reduce.Ports.StraddleFamily
  | .load => .load
  | .store => .store

/-- The pointer-digit segments of a Zicclsm family at record exponent $m$ for an index of `bits`
bits: for each of the $\lceil \mathrm{bits}/4 \rceil$ balanced digits of width $w$, the segments
$m + b$ for $b = w - 1$ down to $0$. -/
def digitSegments (exponent bits : ℕ) : List ℕ :=
  (straddleWidths bits).flatMap fun width =>
    (List.range width).reverse.map (exponent + ·)

/-- The segment offsets of a Zicclsm family: the old-value segment $7$, the store's source
segment $6$, the flag segments $0$ (26 for loads, 11 for stores), then the cycle-pointer digits
and the RAM-base digits. A segment of a table of $2^m$ records has exponent $m$ plus its offset.
`crates/binary-jolt-arith/src/straddle/geometry.rs::Family::segments`,
`crates/binary-jolt-arith/src/straddle/geometry.rs::Segment::log_size` -/
def straddleOffsets (logT logKRam : ℕ) (family : StraddleFamily) : List ℕ :=
  (match family with
    | .load => 7 :: List.replicate family.port.flagCount 0
    | .store => 7 :: 6 :: List.replicate family.port.flagCount 0) ++
    digitSegments 0 logT ++ digitSegments 0 logKRam

/-- The rectangle exponents of a Zicclsm family with capacity `capacity`: none for an absent
family. Otherwise each segment contributes one piece per rank span of the capacity, segments
outermost and spans largest first, and a span of $2^k$ records adds $k$ to the segment's offset.
No piece covers the virtual suffix above the capacity.
`crates/binary-jolt-arith/src/straddle/geometry.rs::Segment::pieces`,
`crates/binary-jolt-arith/src/family/capacity/table.rs::RecordTable::rank_spans`,
`crates/binary-jolt-verifier/src/statement/straddle.rs::FamilyDescriptor::straddle_rectangles` -/
def straddleSegments (logT logKRam : ℕ) (family : StraddleFamily) (capacity : ℕ) : List ℕ :=
  (straddleOffsets logT logKRam family).flatMap fun offset =>
    (dyadicSpans capacity).map (· + offset)

/-- The stored indicator cells of one record pointer of $d$ chunks over the $t$ trace bits:
$\sum_i (2^{w_i} - 1)$. -/
def pointerCells (logT pointerChunks : ℕ) : ℕ :=
  ((Layout.balancedWidths logT pointerChunks).map Layout.indicators).sum

/-- The native read addresses alone determine the native sheet count. Family records may
extend the committed table beyond these sheets.
`crates/binary-jolt-arith/src/layout.rs::Layout::log_sheets` -/
def Placement.nativeLogSheets (placement : Placement) (logKBytecode logKRam : ℕ) : ℕ :=
  Nat.clog 2 ((Layout.usedColumns (placement.widths logKBytecode logKRam) + 255) / 256)

/-- One segment per dyadic span of the reserved slots of a separate upper segment, largest
first. A span of $2^k$ slots at stride $2^s$ has exponent $k + s$.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::segments` -/
def IntegerPlacement.upperSegments (integer : IntegerPlacement) : List ℕ :=
  integer.upper.toList.flatMap fun (slots, width) => (dyadicSpans slots).map (· + width)

/-- The shared advice words, then any separate upper segment. In an interleaved word the
two halves occupy even and odd cells.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::segments` -/
def IntegerPlacement.adviceSegments (integer : IntegerPlacement) : List ℕ :=
  let stride := integer.adviceWidth + if integer.inWord then 1 else 0
  (dyadicSpans integer.ranks).map (· + stride) ++ integer.upperSegments

/-- The pointer rectangles follow the advice. Each block of indicator cells has one
rectangle per span of ranks, with both lists in decreasing order of size.
`crates/binary-jolt-arith/src/family/unified_layout.rs::Choice::variable` -/
def integerSegments (logT : ℕ) (integer : IntegerPlacement) : List ℕ :=
  integer.adviceSegments ++
    (dyadicSpans (pointerCells logT integer.pointerChunks)).flatMap fun width =>
      (dyadicSpans integer.ranks).map (width + ·)

/-- The prefix of load and store rectangles, in the order in which the verifier takes them.
`crates/binary-jolt-verifier/src/statement/straddle.rs::FamilyDescriptor::straddle_rectangles` -/
def Header.straddlePrefix {configuration : Configuration} {logT : ℕ}
    (header : Header configuration logT) (family : StraddleFamily) : List ℕ :=
  straddleSegments logT header.logKRam.toNat family (header.familySlots family)

/-- The exponent at each rectangle index, including the prefix before the M records.
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::place_native_prefix` -/
def Placement.segments (placement : Placement) {configuration : Configuration} {logT : ℕ}
    (header : Header configuration logT) : List ℕ :=
  StraddleFamily.all.flatMap header.straddlePrefix ++
    placement.integer.toList.flatMap (integerSegments logT)

/-! ### Rectangle allocation -/

/-- Free rectangles and assignments after placing a prefix of the sorted segments.
The original indices recover the verifier's order after allocation. -/
structure Allocation where
  /-- The current row exponent, including the trace rows. -/
  logRows : ℕ
  /-- The unused dyadic rectangles. -/
  free : List Rect
  /-- The original segment index and its assigned rectangle. -/
  placed : List (ℕ × Rect)

/-- The aligned blocks between the last native column and the end of the sheet.
`crates/binary-jolt-arith/src/family/segments.rs::Placement::spare` -/
def spareRectangles (logT used : ℕ) : List Rect :=
  (dyadicSpans (Layout.width - used)).foldl (fun free width =>
    let start := (free.head?.map Rect.column).getD Layout.width
    ⟨start - 2 ^ width, 0, width, logT⟩ :: free) []

/-- The order of suitable free rectangles, widest first, then smallest area and earliest
row and column. `crates/binary-jolt-arith/src/family/segments/free_rects.rs::FreeRects::take` -/
def Rect.preference (rect : Rect) : ℕ × ℕ × ℕ × ℕ :=
  (8 - rect.logColumns, rect.logCells, rect.row, rect.column)

/-- The spare halves after cutting the requested rectangle from the top left. The allocator
splits rows first, keeping as many columns as the segment can use.
`crates/binary-jolt-arith/src/family/segments/free_rects.rs::FreeRects::carve` -/
def Rect.remainders (rect : Rect) (width height : ℕ) : List Rect :=
  ((List.range' height (rect.logRows - height)).map fun exponent =>
    { rect with row := rect.row + 2 ^ exponent, logRows := exponent }) ++
  ((List.range' width (rect.logColumns - width)).map fun exponent =>
    { rect with column := rect.column + 2 ^ exponent, logColumns := exponent, logRows := height })

/-- Allocate one segment, doubling the row count until a new sheet block fits if no spare
rectangle suffices. Reject growth past the verifier's row limit.
`crates/binary-jolt-arith/src/family/segments.rs::Site::place_in_order` -/
def Allocation.assign (state : Allocation) (segment : ℕ × ℕ) : Option Allocation := do
  let (index, size) := segment
  let fits := state.free.filter fun rect => size ≤ rect.logCells
  let best := (fits.mergeSort fun left right => !(keyLt right.preference left.preference)).head?
  let (chosen, free, rows) ← match best with
    | some rect => pure (rect, state.free.erase rect, state.logRows)
    | none => do
      let height := max state.logRows (size - 8)
      guard (height + 1 ≤ maxLogRows)
      let block := fun exponent => Rect.mk 0 (2 ^ exponent) 8 exponent
      let skipped := (List.range' state.logRows (height - state.logRows)).map block
      pure (block height, skipped ++ state.free, height + 1)
  let width := min size chosen.logColumns
  let height := size - width
  let rect := { chosen with logColumns := width, logRows := height }
  return ⟨rows, chosen.remainders width height ++ free, (index, rect) :: state.placed⟩

/-- Assign every segment and return the rectangles in input order. The alignment retry
gives the interleaved words priority. Equal sizes retain their original order.
`crates/binary-jolt-arith/src/family/segments.rs::SegmentOrder::with_leading` -/
def allocate (logT used : ℕ) (segments : List ℕ) (leading : ℕ → Bool) :
    Option (ℕ × List Rect) := do
  guard (logT ≤ maxLogRows ∧ used ≤ Layout.width)
  let order := segments.zipIdx.map Prod.swap
  let sorted := order.mergeSort fun left right =>
    if leading left.1 == leading right.1 then decide (right.2 ≤ left.2) else leading left.1
  let initial : Allocation := ⟨logT, spareRectangles logT used, []⟩
  let result ← sorted.foldlM Allocation.assign initial
  let ordered := result.placed.mergeSort fun left right => decide (left.1 ≤ right.1)
  return (result.logRows - logT, ordered.map Prod.snd)

/-! ### Selection of pointers and native widths -/

/-- The allowed balanced digit counts, in order of increasing cells per record. A count
drops out if fewer digits need no more cells.
`crates/binary-jolt-arith/src/family/pointer/packed.rs::pareto_pointer_frontier` -/
def pointerFrontier (logT : ℕ) : List ℕ :=
  let allowed := (List.range' 1 (min 12 logT)).filter fun chunks =>
    logT ≤ 12 * chunks && pointerCells logT chunks ≤ 512
  (allowed.filter fun chunks => allowed.all fun smaller =>
    chunks ≤ smaller || pointerCells logT chunks < pointerCells logT smaller).reverse

/-- The common advice stride is the narrowest reserved hint. The first eight M classes have
64 hint bits and the five word classes have 32. Wide records share a word with the upper
half only when `interleave` permits it and the two halves have equal padded capacity.
Otherwise the upper segment reserves one 32-cell slot per reserved wide record.
`crates/binary-jolt-arith/src/integer/class.rs::IntegerClass::hint_bits`,
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::new` -/
def adviceLayout (capacities : Fin mClassCount → ℕ) (interleave : Bool) (chunks : ℕ) :
    IntegerPlacement :=
  let reserved := ∑ opcode, capacities opcode
  let wide := (Piop.Integer.Records.MOpcode.all.map fun opcode =>
    if Piop.Integer.Records.MOpcode.width opcode = 64 then capacities opcode.index else 0).sum
  let mixed := decide (0 < wide ∧ wide < reserved)
  let inWord := mixed && interleave && Nat.clog 2 wide == Nat.clog 2 reserved
  { pointerChunks := chunks
    ranks := reserved
    adviceWidth := if wide = reserved then 6 else 5
    upper := if mixed && !inWord then some (wide, 5) else none
    inWord := inWord
    capacities := List.ofFn capacities }

/-- A candidate's native layout, the key Rust assigns to its address digits and the two
costs that distinguish placements of the same size.
`crates/binary-jolt-arith/src/family/unified_layout.rs::UnifiedPlan::cost` -/
structure Candidate where
  /-- The selected chunks and rectangles. -/
  placement : Placement
  /-- Address chunk count, largest count, occupied indicators and RAM chunk count. -/
  nativeKey : ℕ × ℕ × ℕ × ℕ
  /-- Whether a packed read shares the last native 64-bit word. -/
  mixed : Bool
  /-- Whether any interleaved word spans several rows. -/
  narrowed : Bool

/-- Compare the sheet count, word sharing, alignment and finally the native key.
Without M, only the sheet count and native key enter the comparison.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::RetainedChoices::choose`,
`crates/binary-jolt-arith/src/family/unified_layout.rs::UnifiedPlan::select_with` -/
def Candidate.before (left right : Candidate) : Bool :=
  if left.placement.logSheets != right.placement.logSheets then
    decide (left.placement.logSheets < right.placement.logSheets)
  else if left.mixed != right.mixed then !left.mixed
  else if left.narrowed != right.narrowed then !left.narrowed
  else keyLt left.nativeKey right.nativeKey

/-- One native key and the two chunk counts it ranks. -/
abbrev AddressChoice := (ℕ × ℕ × ℕ × ℕ) × ℕ × ℕ

/-- The allocator repeats the packed-read flag of each straddle segment for every
physical rank span. Old words and the store source use packed reads.
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::prefix_entries`,
`crates/binary-jolt-arith/src/straddle/geometry.rs::Segment::pieces` -/
def Header.straddlePackedReads {configuration : Configuration} {logT : ℕ}
    (header : Header configuration logT) (family : StraddleFamily) : List Bool :=
  let spans := dyadicSpans (header.familySlots family)
  (straddleOffsets logT header.logKRam.toNat family).zipIdx.flatMap fun (_, segment) =>
    spans.map fun _ => segment == 0 || (family == .store && segment == 1)

/-- Test a choice of native addresses and optional M digits. Retry with word segments
first if this can align the interleaved advice at no extra sheet cost. Only the old and
source word segments of the straddle prefix count as packed reads.
`crates/binary-jolt-arith/src/family/unified_layout.rs::PlacementInput::place`,
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::prefix_entries` -/
def placeCandidate {configuration : Configuration} {logT : ℕ}
    (header : Header configuration logT) (choice : AddressChoice)
    (integer : Option IntegerPlacement) : Option Candidate := do
  let (key, bytecode, ram) := choice
  let used := Layout.fixedColumns + key.2.2.1
  let layout : Placement := ⟨bytecode, ram, 0, integer, []⟩
  let segments := layout.segments header
  let packed := StraddleFamily.all.flatMap header.straddlePackedReads
  let first := packed.length
  let word := fun index => integer.any fun advice =>
    advice.inWord && first ≤ index && index < first + advice.adviceSegments.length
  let narrow := fun (rects : List Rect) => rects.zipIdx.any fun (rect, index) =>
    word index && integer.any fun advice => rect.logColumns < advice.adviceWidth + 1
  let largest ← allocate logT used segments (fun _ => false)
  let retry := if narrow largest.2 then allocate logT used segments word else none
  let (sheets, rects) := match retry with
    | some result => if result.1 ≤ largest.1 && !narrow result.2 then result else largest
    | none => largest
  let mixed := integer.isSome && rects.zipIdx.any fun (rect, index) =>
    packed.getD index true && rect.row < 2 ^ logT && rect.column < (used + 63) / 64 * 64
  return ⟨{ layout with logSheets := sheets, rects := rects }, key, mixed, narrow rects⟩

/-- The sheet exponent needed for a given area on a gap-free native sheet.
`crates/binary-jolt-arith/src/family/unified_layout.rs::Budget::fit` -/
def sheetsForArea (logT used area : ℕ) : ℕ :=
  let rows := 2 ^ logT
  Nat.clog 2 ((used + (area + rows - 1) / rows + 255) / 256)

/-- Prefer the widest pointer that fits 64 cells unless the most compact pointer saves
sheets at the smallest native width. The remaining choices are successive upgrades.
`crates/binary-jolt-arith/src/family/unified_layout.rs::Baseline::choose` -/
def baselinePointers (logT used : ℕ) (area : ℕ → ℕ) : Option (List ℕ) := do
  let frontier := pointerFrontier logT
  let compact ← frontier.head?
  let preferred := ((frontier.filter fun chunks =>
    pointerCells logT chunks ≤ 64).getLast?).getD compact
  let sheets := fun chunks => sheetsForArea logT used (area chunks)
  let start := if sheets compact < sheets preferred then compact else preferred
  guard (logT + sheets start ≤ maxLogRows)
  return frontier.dropWhile (· != start)

/-- With only one pointer table, the next wider pointer wins if the saved certificate
entries cover its added coefficients and it needs no more sheets.
`crates/binary-jolt-arith/src/family/unified_layout.rs::Baseline::upgrade` -/
def upgradePointer (logT logRecords : ℕ) (sheets : ℕ → ℕ) (current : ℕ) : List ℕ → ℕ
  | [] => current
  | wider :: rest =>
    let extra := pointerCells logT wider - pointerCells logT current
    if 3 * extra ≤ (current - wider) * 2 ^ (logRecords + 1) ∧ sheets wider = sheets current
    then upgradePointer logT logRecords sheets wider rest
    else current

/-- Select native digits and an M pointer jointly. The straddle blocks are independent of
the native RAM digits, so every candidate starts with the same baseline pointer.
`crates/binary-jolt-arith/src/family/unified_layout.rs::UnifiedPlan::select_with` -/
def selectInteger {configuration : Configuration} {logT : ℕ}
    (header : Header configuration logT) (capacities : Fin mClassCount → ℕ)
    (addresses : List AddressChoice) (interleave : Bool) : Option Candidate := do
  let advice := adviceLayout capacities interleave
  let fixed := StraddleFamily.all.flatMap header.straddlePrefix
  let area := fun chunks => ((fixed ++ integerSegments logT (advice chunks)).map (2 ^ ·)).sum
  let used := fun (choice : AddressChoice) => Layout.fixedColumns + choice.1.2.2.1
  let minimum ← (addresses.map used).min?
  let start :: upgrades ← baselinePointers logT minimum area | none
  let candidates := addresses.filterMap fun choice => do
    let sheets := fun chunks => sheetsForArea logT (used choice) (area chunks)
    guard (sheets start = sheetsForArea logT minimum (area start))
    let chunks := upgradePointer logT (Nat.clog 2 (advice start).ranks) sheets start upgrades
    placeCandidate header choice (some (advice chunks))
  return ← (candidates.mergeSort Candidate.before).head?

/-- The placement computed for the header's reserved M capacities. The capacities, not the live
counts, size every M segment. An absent M reservation retains the original address selection,
even when the live counts are zero, and a present M class with no live record still reserves its
capacity. The capacities must fit the trace rows. A narrowed word triggers the separate
upper-segment trial. Finally the verifier pads ranks only when no component of the placement
cost increases.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_native_entries`,
`crates/binary-jolt-arith/src/family/capacity/maps.rs::Reserved::new`,
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::with_integer_capacities` -/
def selectedPlacement {configuration : Configuration} {logT : ℕ}
    (header : Header configuration logT) (logKBytecode : ℕ) : Option Placement := do
  let capacities := header.integerCapacity
  let addresses := chunkCandidates logKBytecode header.logKRam.toNat
  let retained ← ((addresses.filterMap fun choice => placeCandidate header choice none).mergeSort
    Candidate.before).head?
  if (∑ opcode, capacities opcode) = 0 then return retained.placement
  guard ((∑ opcode, capacities opcode) ≤ 2 ^ logT)
  let interleaved ← selectInteger header capacities addresses true
  let selected ← if interleaved.narrowed then do
      let separate ← selectInteger header capacities addresses false
      pure (if separate.placement.logSheets ≤ interleaved.placement.logSheets then separate
        else interleaved)
    else pure interleaved
  let some integer := selected.placement.integer | none
  let padded := { integer with ranks := 2 ^ Nat.clog 2 integer.ranks }
  let choice := (selected.nativeKey, selected.placement.bytecodeChunks, selected.placement.ramChunks)
  if let some trial := placeCandidate header choice (some padded) then
    if trial.placement.logSheets ≤ selected.placement.logSheets &&
        (!trial.mixed || selected.mixed) && (!trial.narrowed || selected.narrowed) then
      return trial.placement
  return selected.placement

-- Three store slots split both the old words and the source into two pieces.
-- The second source piece shares a native word with the (2, 3) address choice.
#guard (selectedPlacement (configuration := Configuration.rv64imZicclsm) (logT := 2)
    ⟨9, 0, [⟨.straddleStore, 3, none⟩, ⟨.m 0, 1, some 1⟩]⟩ 5).map
    (fun p => (p.bytecodeChunks, p.ramChunks)) == some (1, 4)

/-- The placement is the one selected for the header's reserved capacities, and it passes the
execution checks at its own widths. Rectangle index `i` belongs to segment `i`, including when
other segments have the same size. The live counts enter only when the verifier binds them to the
reservation, and the header's entries already bound each count by its capacity.
`crates/binary-jolt-arith/src/family/segments.rs::Placement::from_admitted_rects`,
`crates/binary-jolt-arith/src/family/capacity/maps.rs::Reserved::bind` -/
def PlacementAdmitted (registration : Registration) {logT : ℕ}
    (header : Header registration.configuration logT) (logKBytecode : ℕ)
    (placement : Placement) : Prop :=
  selectedPlacement header logKBytecode = some placement ∧
    LayoutFacts logKBytecode header.logKRam.toNat
      (placement.widths logKBytecode header.logKRam.toNat) ∧
    logT + placement.logSheets ≤ maxLogRows ∧
    placement.rects.map Rect.logCells = placement.segments header ∧
    (∀ rect ∈ placement.rects, rect.Inside (logT + placement.logSheets) ∧
      (Layout.usedColumns (placement.widths logKBytecode header.logKRam.toNat) ≤ rect.column ∨
        2 ^ logT ≤ rect.row)) ∧
    placement.rects.Pairwise Rect.Disjoint

instance (registration : Registration) {logT : ℕ}
    (header : Header registration.configuration logT) (logKBytecode : ℕ) (placement : Placement) :
    Decidable (PlacementAdmitted registration header logKBytecode placement) := by
  unfold PlacementAdmitted; infer_instance

end BinaryJoltQed.Spec
