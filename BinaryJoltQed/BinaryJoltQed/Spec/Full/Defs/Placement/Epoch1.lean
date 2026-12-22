import BinaryJoltQed.Spec.Full.Defs.Placement

/-!
# Epoch-1 placement geometry

Epoch 1 commits fewer columns per record. An Xgf128 record keeps one 64-bit high increment and
a Zbc record one 64-bit complementary word, each beside its cycle pointer. The pointer drops the
three flag columns of epoch 5. A crossing load keeps only its cycle and base pointer blocks. A
crossing store adds one 128-bit Delta segment in front of them. Public class tiles replace the old
flags, so one family table spans all classes of the family and its height follows the family's
capacity sum.

A binary family has two placements. The retained placement, which the verifier's statement uses,
stores a balanced pointer with every indicator column and splits each logical group over the
spans of the family capacity (`BinaryFamily.segments`, `BinaryFamily.cell`,
`BinaryFamily.pointerCharges`). The planner placement stores an affine pointer, which omits one
indicator per digit, and lays the stored columns of a table of `2^n` records out in tiles: in the
natural mode the word and each digit keep their own tile, and in the compact mode the stored
columns run on through tiles of decreasing power-of-two widths (`plannerSegments`,
`plannerSources`). Only the descriptor and prover tests build planner shapes, so no verifier
statement here depends on them.

The definitions here sit beside the epoch-5 ones of `Spec/Full/Defs/Placement.lean`. They reuse
every entry-independent part: rectangles, native layouts, the Keccak shapes, the M reservation and
the selection keys. Functions of a placement take it as an explicit argument, so that they do not
collide with the epoch-5 methods of `Placement`.

## Main definitions

* `binaryPointerColumns`: the auxiliary columns of a flagless balanced pointer.
* `BinaryFamily`, `BinaryFamily.groupWidths`, `BinaryFamily.segments`, `BinaryFamily.cell`,
  `BinaryFamily.pointerCharges`: the retained tiles and charges of a GF or Zbc family.
* `affineColumns`, `PlannerMode`, `plannerTiles`, `plannerSegments`, `plannerSources`,
  `plannerSource`: the planner tiles of a binary family and the logical column in each tile cell.
* `straddleOffsetsOn`, `straddleOffsets`, `straddleSegments`: the tiles of the crossing families.
* `integerReservation`, `RecordEntries.reserved`: the M ranks and the capacity header.
* `Mirrors`, `PlacementAdmitted`, `Mirrors.choosePlacement`: the committed placement.
* `chargesOf`, `boundOf`: the native and resource budget.
-/

namespace BinaryJoltQed.Full.Epoch1

open Bytecode

/-! ### Binary families -/

/-- The auxiliary columns of a binary pointer of `count` balanced digits over `bits` cycle bits.
The digits sit side by side from column zero, `2^w` columns for a digit of width `w`, and the
total rounds up to a power of two. Epoch 1 drops the three flag columns in front.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::PointerLayout::without_flags` -/
def binaryPointerColumns (bits count : ℕ) : ℕ :=
  2 ^ clog2 ((Protocol.Layout.balancedWidths bits count).map (2 ^ ·)).sum

/-- One present binary family, Xgf128 or Zbc, with the capacity sum of its three classes.
`crates/binary-jolt-verifier/src/statement.rs::BinaryFamily` -/
structure BinaryFamily where
  /-- The family is Xgf128, else Zbc. -/
  gf : Bool
  /-- The family reservation: the sum of its class capacities. -/
  capacity : ℕ
  deriving DecidableEq, Repr

/-- The family kind of a binary family. -/
def BinaryFamily.kind (family : BinaryFamily) : FamilyKind :=
  if family.gf then .gfMultiply else .carrylessMultiply

/-- The present binary families of the entries, Xgf128 before Zbc. A family is present when its
capacity sum is positive.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor/retained.rs::RetainedInput::capacity`,
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::RetainedShape::new` -/
def binaryFamilies (entries : RecordEntries) : List BinaryFamily :=
  [true, false].filterMap fun gf =>
    let capacity := familyCapacity entries (if gf then .gfMultiply else .carrylessMultiply)
    if capacity = 0 then none
    else some
      { gf := gf
        capacity := capacity }

/-- The logical group widths of both families: one 64-bit word, then the `aux` pointer columns.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::BinaryRecordShape::group_widths` -/
def BinaryFamily.groupWidths (_family : BinaryFamily) (aux : ℕ) : List ℕ :=
  [64, aux]

/-- The retained segment exponents: for each group of width `w` and each span `2^s` of the
capacity, the segment `log₂ w + s`. Groups come first, then spans.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::BinaryRecordShape::segment_exponents` -/
def BinaryFamily.segments (family : BinaryFamily) (aux : ℕ) : List ℕ :=
  (family.groupWidths aux).flatMap fun width =>
    (capacitySpans family.capacity).map (Nat.log2 width + ·)

/-- The segments of the present binary families selected by `gf`. -/
def binarySegments (entries : RecordEntries) (aux : ℕ) (gf : Bool) : List ℕ :=
  ((binaryFamilies entries).filter (·.gf == gf)).flatMap (·.segments aux)

/-- The committed cell in the retained placement of logical column `column` of group `group` at
family rank `rank`. The rank
lies in span `i` of the capacity, and rectangle `group · k + i` holds that span, where `k` is the
number of spans. Local index `(rank - start) · w + column` picks the cell.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::BinaryRecordShape::encode_record_into`,
`crates/binary-jolt-arith/src/family/segments.rs::Rect::cell` -/
def BinaryFamily.cell (family : BinaryFamily) (aux : ℕ) (rects : List Rect)
    (group column rank : ℕ) : Option (ℕ × ℕ) := do
  let width ← (family.groupWidths aux)[group]?
  let ranges := capacityRanges family.capacity
  let index ← ranges.findIdx? fun range => range.1 ≤ rank && rank < range.1 + 2 ^ range.2
  let range ← ranges[index]?
  let rect ← rects[group * ranges.length + index]?
  if column < width then some (rect.cell ((rank - range.1) * width + column)) else none

/-- The pointer charges of one binary family in the retained placement, with a pointer of `d`
balanced digits over `logT` cycle bits. Each of the `aux` columns is read `3p + 2(d + 1) + 1` times: a GF family reads
`p = 2d` digits and a Zbc family `p = d`, every balanced digit has a mirror, and one scratch
vector adds 1.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::BinaryRecordShape::pointer_expansion_entries` -/
def BinaryFamily.pointerCharges (family : BinaryFamily) (logT digits : ℕ) : PortCharges :=
  let aux := binaryPointerColumns logT digits
  let pointerReads := digits * (if family.gf then 2 else 1)
  { coefficientEntries := aux
    pointerReadEntries := aux * (3 * pointerReads + 2 * (digits + 1) + 1) }

/-! ### The planner placement of a binary family -/

/-- The stored columns of each digit of an affine pointer of `count` balanced digits over `bits`
cycle bits: `2^w - 1` for a digit of width `w`, lowest digit first. The digits sit side by side
from column zero of the pointer group.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::PointerLayout::affine_digits` -/
def affineColumns (bits count : ℕ) : List ℕ :=
  (Protocol.Layout.balancedWidths bits count).map fun width => 2 ^ width - 1

/-- The two tile layouts of the planner. -/
inductive PlannerMode where
  /-- Each word and each digit keeps its own tile. -/
  | natural
  /-- The stored columns run on through tiles of decreasing power-of-two widths. -/
  | compact
  deriving DecidableEq, Repr

/-- The column exponents of the planner tiles of a binary family. The natural mode has the 64-bit
word, then one tile of `2^w` columns per digit, whose first column stays empty. The compact mode
has one tile per set bit of the stored column count `64 + Σ (2^w - 1)`, largest first.
`crates/binary-jolt-arith/src/family/planner.rs::choice` -/
def plannerTiles (bits count : ℕ) : PlannerMode → List ℕ
  | .natural => 6 :: Protocol.Layout.balancedWidths bits count
  | .compact => capacitySpans (64 + (affineColumns bits count).sum)

/-- The physical segment exponents of a planner placement for a table of `2^records` records: each
tile exponent plus the record exponent.
`crates/binary-jolt-arith/src/family/planner.rs::choice` -/
def plannerSegments (records bits count : ℕ) (mode : PlannerMode) : List ℕ :=
  (plannerTiles bits count mode).map (records + ·)

/-- The stored logical columns in order: the 64 word columns of group 0, then the affine pointer
columns of group 1. -/
def plannerKept (bits count : ℕ) : List (ℕ × ℕ) :=
  (List.range 64).map (0, ·) ++ (List.range (affineColumns bits count).sum).map (1, ·)

/-- Cut a list into consecutive pieces of the sizes `2^e` for the exponents `e`. -/
def cutTiles {α : Type} (items : List α) : List ℕ → List (List α)
  | [] => []
  | exponent :: rest => items.take (2 ^ exponent) :: cutTiles (items.drop (2 ^ exponent)) rest

/-- The logical `(group, column)` of each cell of each planner tile, `none` for an empty cell. A
natural digit tile leaves its first cell empty and holds the digit's stored columns after it. A
compact tile holds the next stored columns.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::BinaryRecordShape::from_choice` -/
def plannerSources (bits count : ℕ) : PlannerMode → List (List (Option (ℕ × ℕ)))
  | .natural =>
    let columns := affineColumns bits count
    ((List.range 64).map fun column => some (0, column)) ::
      columns.zipIdx.map fun (size, digit) =>
        none :: (List.range size).map fun column => some (1, (columns.take digit).sum + column)
  | .compact =>
    cutTiles ((plannerKept bits count).map some) (plannerTiles bits count .compact)

/-- The logical column held by cell `column` of planner tile `tile`, if any.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::BinaryRecordShape::physical_source` -/
def plannerSource (bits count : ℕ) (mode : PlannerMode) (tile column : ℕ) : Option (ℕ × ℕ) :=
  ((plannerSources bits count mode)[tile]?.bind (·[column]?)).join

/-! ### Keccak partitions and crossing families -/

/-- The present Keccak partitions with their capacities, short before sponge. -/
def keccakPartitions (entries : RecordEntries) : List (Bool × ℕ) :=
  [false, true].filterMap fun sponge =>
    (entries.get (.keccak sponge)).map fun entry => (sponge, entry.capacity)

/-- The segments of the present Keccak partitions on the native digits `widths`, short before
sponge. It is `none` where a partition shape fails.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor/retained.rs::build_keccak` -/
def keccakSegmentsOn (logT : ℕ) (widths : Protocol.Layout.ChunkWidths)
    (entries : RecordEntries) : Option (List ℕ) :=
  (keccakPartitions entries).foldlM
    (fun segments partition =>
      (keccakSegments partition.1 partition.2 logT widths.ram).map (segments ++ ·))
    []

/-- The exponent offsets of the segments of a crossing family over cycle digits `cycle` and base
digits `base`. A store starts with its Delta segment of 128 increment bits (`6 + log₂ 2`). The
indicator blocks of the cycle digits and then of the base digits follow, low digit first.
`crates/binary-jolt-arith/src/straddle/geometry.rs::Family::segments`,
`crates/binary-jolt-arith/src/straddle/geometry.rs::Segment::log_size` -/
def straddleOffsetsOn (store : Bool) (cycle base : List ℕ) : List ℕ :=
  (if store then [7] else []) ++ straddleBlocks cycle ++ straddleBlocks base

/-- The exponent offsets of a crossing family over the balanced digits of `logT` and `logKRam`.
`crates/binary-jolt-verifier/src/statement/straddle.rs::segments` -/
def straddleOffsets (store : Bool) (logT logKRam : ℕ) : List ℕ :=
  straddleOffsetsOn store (straddleDigits logT) (straddleDigits logKRam)

/-- The family kind of a crossing family. -/
def straddleKind (store : Bool) : FamilyKind :=
  if store then .straddleStore else .straddleLoad

/-- The segments of the present crossing families, loads before stores. A family is present when
its capacity sum is positive, and each of its segments expands over the spans of that sum,
segment-major.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor/retained.rs::build_straddles` -/
def straddleSegments (logT logKRam : ℕ) (entries : RecordEntries) : List ℕ :=
  [false, true].flatMap fun store =>
    (straddleOffsets store logT logKRam).flatMap fun offset =>
      (capacitySpans (familyCapacity entries (straddleKind store))).map (· + offset)

/-- Some present family needs retained rectangles: Xgf128, Zbc, Keccak or a crossing family.
`crates/binary-jolt-verifier/src/statement.rs::FamilyDescriptor::with_retained_layout` -/
def retained (entries : RecordEntries) : Bool :=
  entries.any fun entry =>
    entry.type.family == .gfMultiply || entry.type.family == .carrylessMultiply ||
      entry.type.family == .keccak || entry.type.family == .straddleLoad ||
      entry.type.family == .straddleStore

/-- The retained segments on a native layout with `aux` pointer columns: Xgf128, Keccak, Zbc,
then the crossing families.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::RetainedShape::new` -/
def retainedSegmentsOn (logT logKRam logKBytecode : ℕ)
    (entries : RecordEntries) (native : NativeLayout) (aux : ℕ) : Option (List ℕ) := do
  let keccak ← keccakSegmentsOn logT (native.widths logKBytecode logKRam) entries
  some (binarySegments entries aux true ++ keccak ++ binarySegments entries aux false ++
    straddleSegments logT logKRam entries)

/-! ### The M reservation -/

/-- The M reservation of the capacities of the entries, `none` when no M class is present. The
physical ranks `IntegerReservation.ranks` may exceed the declared sum when `padded` holds.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::capacities` -/
def integerReservation (entries : RecordEntries) (inWord padded : Bool) :
    Option IntegerReservation :=
  let capacities := fun opcode => entries.capacityOf (.m opcode)
  if ((List.finRange 13).map capacities).sum = 0 then none
  else some { capacities := capacities, inWord := inWord, padded := padded }

/-- The live M records `L`, the sum of the M counts. They occupy the shared ranks `[0, L)`.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::live` -/
def integerLive (entries : RecordEntries) : ℕ :=
  ((List.finRange 13).map fun opcode => entries.liveCount (.m opcode)).sum

/-- The declared M reservation `B`, the sum of the M capacities.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_shared` -/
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

/-- The capacity header: each M and Xbigint count is raised to its capacity. The placement and
the plan read only capacities, so they serve every count that fits them.
`crates/binary-jolt-verifier/src/statement/bigint.rs::FamilyDescriptor::bigint_capacities` -/
def RecordEntries.reserved (entries : RecordEntries) : RecordEntries :=
  entries.map fun entry =>
    if entry.type.isInteger then { entry with count := entry.count.map fun _ => entry.capacity }
    else entry

/-! ### The geometry mirrors -/

/-- The geometry that Rust computes and that later work mirrors as executable Lean, over epoch-1
entries. The fields match `Full.Mirrors`. Only the entry type changes.
`crates/binary-jolt-verifier/src/statement.rs::FamilyDescriptor` -/
structure Mirrors where
  /-- The digit widths of the Xbigint call pointer over `logT`.
  `crates/binary-jolt-verifier/src/bitz/bigint/pointer.rs::BigintPointer::geometry` -/
  bigintPointerWidths : ℕ → List ℕ
  /-- The allocator, as in `Full.Mirrors.allocate`.
  `crates/binary-jolt-arith/src/family/segments.rs::Site::place` -/
  allocate : Configuration → NativeLayout → ℕ → ℕ → ℕ → List ℕ → Option (ℕ × List Rect)
  /-- The M and Xbigint placement over the retained placement, for a configuration, `logT`,
  `logKRam`, `logKBytecode` and the capacity header.
  `crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::with_integer_capacities`,
  `crates/binary-jolt-verifier/src/statement/bigint.rs::FamilyDescriptor::place_classes` -/
  placeIntegers : Configuration → ℕ → ℕ → ℕ → RecordEntries → Placement → Option Placement
  /-- The BitZ plan for a configuration, `logT` and the capacity header. An inner `none` means
  that no class has a capacity.
  `crates/binary-jolt-verifier/src/admission/descriptor/joint.rs::RegistrationDescriptor::joint_shape` -/
  plan : Configuration → ℕ → RecordEntries → Option (Option JointPlan)

/-! ### Derived geometry of a placement -/

/-- The auxiliary columns of the flagless binary pointer of a placement, zero without a pointer. -/
def binaryAux (placement : Placement) (logT : ℕ) : ℕ :=
  (placement.pointerDigits.map (binaryPointerColumns logT)).getD 0

/-- The retained segments of the placement on its selected native layout.
`crates/binary-jolt-verifier/src/statement/keccak.rs::KeccakPortFamily::place_selected` -/
def retainedSegmentsOf (placement : Placement) (logT logKRam logKBytecode : ℕ)
    (entries : RecordEntries) : Option (List ℕ) :=
  retainedSegmentsOn logT logKRam logKBytecode entries placement.native (binaryAux placement logT)

/-- The segments of the Xbigint classes with a positive capacity, in ordinal order, each with its
advice and pointer segments and then its port tiles on the selected native layout.
`crates/binary-jolt-verifier/src/statement/bigint.rs::FamilyDescriptor::place_classes`,
`crates/binary-jolt-verifier/src/statement/bigint/ports.rs::ClassTiles::placed` -/
def classSegmentsOf (placement : Placement) (mirrors : Mirrors) (logT logKRam logKBytecode : ℕ)
    (entries : RecordEntries) : List ℕ :=
  (List.finRange 10).flatMap fun flavour =>
    let capacity := entries.capacityOf (.bigint flavour)
    if capacity = 0 then []
    else bigintClassSegments flavour capacity (mirrors.bigintPointerWidths logT) ++
      bigintPortSegments flavour capacity (placement.widths logKBytecode logKRam).ram

/-- The binary family `gf` of the entries and its run of rectangles in segment order. It is `none`
when the family is absent or the run is incomplete.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::RetainedShape::place` -/
def binaryRectsOf (placement : Placement) (logT logKRam logKBytecode : ℕ)
    (entries : RecordEntries) (gf : Bool) : Option (BinaryFamily × List Rect) := do
  let family ← (binaryFamilies entries).find? (·.gf == gf)
  let keccak ← keccakSegmentsOn logT (placement.widths logKBytecode logKRam) entries
  let aux := binaryAux placement logT
  let start := if gf then 0 else (binarySegments entries aux true).length + keccak.length
  let count := (family.segments aux).length
  let rects := (placement.rects.drop start).take count
  guard (rects.length = count)
  some (family, rects)

/-- The committed cell of a binary record column of the family `gf` at family rank `rank`.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::BinaryRecordShape::encode_record_into`,
`crates/binary-jolt-arith/src/family/segments.rs::Rect::cell` -/
def binaryCellOf (placement : Placement) (logT logKRam logKBytecode : ℕ)
    (entries : RecordEntries) (gf : Bool) (group column rank : ℕ) : Option (ℕ × ℕ) := do
  let (family, rects) ← binaryRectsOf placement logT logKRam logKBytecode entries gf
  family.cell (binaryAux placement logT) rects group column rank

/-- The pointer and port charges: each binary family, the M pointer and each Keccak partition on
the selected native layout. It is `none` where a Keccak shape fails.
`crates/binary-jolt-verifier/src/admission/bounds.rs::CompilationBound::staged` -/
def chargesOf (placement : Placement) (cfg : Configuration) (logT logKRam logKBytecode : ℕ)
    (entries : RecordEntries) : Option PortCharges := do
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
digits to the charges.
`crates/binary-jolt-verifier/src/admission/bounds.rs::CompilationBound::staged` -/
def boundOf (placement : Placement) (cfg : Configuration) (logT logKRam logKBytecode : ℕ)
    (entries : RecordEntries) : Option CompilationBound := do
  let charges ← chargesOf placement cfg logT logKRam logKBytecode entries
  some
    { tiles := placement.allRects.length
      coefficientEntries :=
        placement.native.coefficientEntries logKBytecode logKRam + charges.coefficientEntries
      pointerReadEntries := charges.pointerReadEntries }

/-- The placement is a valid epoch-1 placement of the capacities. `Mirrors.choosePlacement`
selects one. The clauses match `Full.Placement.Admitted`, with the epoch-1 segments.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::RetainedShape::new`,
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::place` -/
structure PlacementAdmitted (mirrors : Mirrors) (logT logKRam logKBytecode : ℕ)
    (entries : RecordEntries) (placement : Placement) : Prop where
  /-- The M reservation is that of the capacities, with some advice choice and padding. -/
  integer : ∃ inWord padded, placement.integer = integerReservation entries inWord padded
  /-- There is an M pointer exactly when some M capacity is positive. -/
  integerPointer : placement.integerPointer.isSome = placement.integer.isSome
  /-- The M pointer is a balanced record pointer over the trace bits. -/
  integerPointerWidths : ∀ widths ∈ placement.integerPointer,
    ∃ count, balancedPointer logT count = some widths
  /-- The M segments are the advice segments of the reservation, then the pointer cells over the
  physical ranks. Without M capacities there are none.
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
  /-- Each retained rectangle has the size of its epoch-1 segment, in order. -/
  rects : retainedSegmentsOf placement logT logKRam logKBytecode entries =
    some (placement.rects.map Rect.logCells)
  /-- Each M rectangle has the size of its M segment. -/
  integerRects : placement.integerRects.map Rect.logCells = placement.integerSegments
  /-- Each Xbigint rectangle has the size of its class segment. -/
  classRects : placement.classRects.map Rect.logCells =
    classSegmentsOf placement mirrors logT logKRam logKBytecode entries
  /-- All rectangles fit the committed table and share no cell. -/
  validSet : Rect.validSet (placement.logRows logT) placement.allRects = true
  /-- On a native layout of one sheet, no rectangle meets the native columns. -/
  avoidsNative : placement.native.logSheets logKBytecode logKRam = 0 →
    placement.allRects.all
      (Rect.avoidsNative logT (placement.native.usedColumns logKBytecode logKRam)) = true

/-! ### Selection of the placement -/

/-- The retained search over epoch-1 segments. It follows `Full.Mirrors.selectRetained`: each
layout of searched chunk counts in one sheet, each searched pointer digit count (only the first
without a binary family), the least key
`(committed sheets, bc + ram, max(bc, ram), indicators, ram, d)`.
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
            (binaryPointerColumns logT digits) with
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

/-- The placement that Rust selects for the epoch-1 capacity header. The default layout must
exist. The retained search runs when a retained family is present. A configuration with M or
Xbigint then places the integer segments over the result.
`crates/binary-jolt-verifier/src/statement.rs::FamilyDescriptor::with_retained_layout`,
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::with_integer_capacities` -/
def Mirrors.choosePlacement (mirrors : Mirrors) (cfg : Configuration)
    (logT logKRam logKBytecode : ℕ) (entries : RecordEntries) : Option Placement := do
  guard (NativeLayout.default logKBytecode logKRam).isSome
  let base ← mirrors.placeRetained cfg logT logKRam logKBytecode entries
  if cfg.m || cfg.xbigint then mirrors.placeIntegers cfg logT logKRam logKBytecode entries base
  else some base

/-! ### Rust test vectors -/

-- `straddle_record_geometry_orders_segments_as_specified`: cycle digits [3, 2], base [2], m = 3.
#guard (straddleOffsetsOn false [3, 2] [2]).map (· + 3) == [5, 4, 3, 4, 3, 4, 3]
#guard (straddleOffsetsOn true [3, 2] [2]).map (· + 3) == [10, 5, 4, 3, 4, 3, 4, 3]
#guard (((straddleOffsetsOn false [3, 2] [2]).map fun x => 2 ^ (x + 3)).sum,
  ((straddleOffsetsOn true [3, 2] [2]).map fun x => 2 ^ (x + 3)).sum) == (8 * 13, 8 * (13 + 128))

-- `binary_words_and_zero_digit_have_the_specified_columns`: a balanced pointer of two digits
-- over six bits has 16 columns, and a family of one record has segments [6, 4].
#guard binaryPointerColumns 6 2 == 16
#guard (BinaryFamily.segments ⟨false, 1⟩ 16, BinaryFamily.segments ⟨true, 1⟩ 16) ==
  ([6, 4], [6, 4])

-- `retained_entries_place_only_present_record_pieces`: CLMUL 20 and CLMULR 8 make one family of
-- capacity 28, whose segments come in two groups of three spans.
#guard (binaryFamilies [⟨.carrylessMultiply 0, 20, some 20⟩, ⟨.carrylessMultiply 2, 8, some 8⟩]).map
  (·.capacity) == [28]
#guard ((BinaryFamily.segments ⟨false, 28⟩ 16).length) == 2 * 3
-- Six trace bits, two digits and record exponent one: the retained placement differs from both
-- planner placements, and each planner placement stores every word and affine pointer column once.
#guard BinaryFamily.segments ⟨false, 2⟩ (binaryPointerColumns 6 2) == [7, 5]
#guard plannerSegments 1 6 2 .natural == [7, 4, 4]
#guard plannerSegments 1 6 2 .compact == [7, 4, 3, 2]
#guard [PlannerMode.natural, .compact].all fun mode =>
  (plannerSources 6 2 mode).map List.length == (plannerTiles 6 2 mode).map (2 ^ ·) &&
    (plannerSources 6 2 mode).flatten.filterMap id == plannerKept 6 2
#guard (plannerSource 6 2 .natural 1 0, plannerSource 6 2 .natural 2 1) == (none, some (1, 7))
-- Twenty-four trace bits and two digits: the first compact tile holds the word and 8128 pointer
-- columns of the 8190 stored ones.
#guard (affineColumns 24 2).sum == 8190 && plannerTiles 24 2 .compact == [13, 5, 4, 3, 2, 1]
#guard (plannerSource 24 2 .compact 0 63, plannerSource 24 2 .compact 0 64,
  plannerSource 24 2 .compact 1 0) == (some (0, 63), some (1, 0), some (1, 8128))

end BinaryJoltQed.Full.Epoch1
