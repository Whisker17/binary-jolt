module

public import Mathlib.Data.List.FinRange

/-!
# Committed column map

The column map of the committed bit table, as computable functions. Every cycle
commits one row of `width = 256` bits. Columns 0–80 hold the fixed fields (`Inc`,
`ShouldBranch`, `JalrLowBit`, the two position chunks and `KeysDiffer`). From column
`fixedColumns = 81` on, the RAM read-address chunks and then the bytecode read-address chunks
store their one-hot digits, and the remaining columns through 255 are spare.

Rust source of truth: `Layout` in `crates/binary-jolt-arith/src/layout.rs`
(`FIXED_COLUMNS`, `balanced_widths`, `Layout::from_widths`, `Layout::address_chunks`,
`Layout::chunks`, `Layout::used_columns`, `Layout::ram_index`).

Two chunk orders appear. Column placement (`chunkStart`, `chunkColumn`, `usedColumns`) puts the
RAM chunks first and the bytecode chunks second, as `Layout::from_widths` does. Rust's
`Layout::chunks()` lists bytecode, then RAM, then the two position chunks; `constraintChunks`
reproduces that order.

The theorems say that the fixed columns are distinct and below `fixedColumns`
(`fixed_columns_distinct`), that every chunk column of an admissible layout is below `width`
(`chunkColumn_lt_width`), and that different (chunk, digit) pairs use different columns at or
above `fixedColumns` (`chunkColumn_injective`).
-/

@[expose] public section

namespace BinaryJoltQed.Protocol.Layout

/-! ## Fixed columns -/

/-- Column of bit `i` of `Inc`, the XOR of the old and new word written by the cycle
(columns 0–63). -/
def incColumn (i : Fin 64) : Nat := i

/-- Column of `SB` (`ShouldBranch`). Rust: `Layout::should_branch`. -/
def shouldBranchColumn : Nat := 64

/-- Column of `JalrLowBit`. Rust: `Layout::jalr_low_bit`. -/
def jalrLowBitColumn : Nat := 65

/-- First column of the position chunk $\mathrm{Pos}_d$: 66 for `d = 0` and 73
for `d = 1`. Rust: `Layout::POS_RA`. -/
def posChunkStart (d : Fin 2) : Nat := 66 + 7 * d

/-- Column of the stored indicator of digit `v + 1` of the 3-bit position chunk
$\mathrm{Pos}_d$ (columns 66–72 and 73–79). Digit `v + 1` sits at
`posChunkStart d + (v + 1) - 1`, following the chunk rule. -/
def posColumn (d : Fin 2) (v : Fin 7) : Nat := 66 + 7 * d + v

/-- Column of `KeysDiffer`. Rust: `Layout::keys_differ`. -/
def keysDifferColumn : Nat := 80

/-- Number of fixed columns, the first column of the first read-address chunk. Rust:
`FIXED_COLUMNS`. -/
def fixedColumns : Nat := 81

/-- Committed columns per cycle on a single-sheet layout ($W=256$).
Rust: `SHEET_COLUMNS`. -/
def width : Nat := 256

/-- The fixed fields of the committed row: the 64 `Inc` bits, `ShouldBranch`,
`JalrLowBit`, the 14 stored position indicators and `KeysDiffer`. -/
inductive FixedColumn
  /-- Bit `i` of `Inc`. -/
  | inc (i : Fin 64)
  /-- `ShouldBranch`. -/
  | shouldBranch
  /-- `JalrLowBit`. -/
  | jalrLowBit
  /-- The stored indicator of digit `v + 1` of position chunk `d`. -/
  | pos (d : Fin 2) (v : Fin 7)
  /-- `KeysDiffer`. -/
  | keysDiffer
  deriving DecidableEq, Repr

/-- The column of a fixed field. -/
def FixedColumn.column : FixedColumn → Nat
  | .inc i => incColumn i
  | .shouldBranch => shouldBranchColumn
  | .jalrLowBit => jalrLowBitColumn
  | .pos d v => posColumn d v
  | .keysDiffer => keysDifferColumn

/-- The fixed columns are pairwise distinct and all below `fixedColumns`. -/
theorem fixed_columns_distinct :
    Function.Injective FixedColumn.column ∧ ∀ f : FixedColumn, f.column < fixedColumns := by
  refine ⟨?_, ?_⟩
  · intro f g h
    cases f <;> cases g <;>
      simp only [FixedColumn.column, incColumn, shouldBranchColumn, jalrLowBitColumn,
        posColumn, keysDifferColumn, FixedColumn.inc.injEq, FixedColumn.pos.injEq,
        Fin.ext_iff, reduceCtorEq] at h ⊢ <;> omega
  · intro f
    cases f <;> simp only [FixedColumn.column, incColumn, shouldBranchColumn,
      jalrLowBitColumn, posColumn, keysDifferColumn, fixedColumns] <;> omega

/-! ## Chunk widths and placement -/

/-- Balanced widths of an index of `bits` bits split into `count` chunks, chunk 0 (the lowest
bits) first: the first `bits % count` chunks have `bits / count + 1` bits and the rest have
`bits / count`. Rust: `balanced_widths`, which returns `None` unless `1 ≤ count ≤ bits`; this
function returns the same list whenever Rust returns one. -/
def balancedWidths (bits count : Nat) : List Nat :=
  (List.range count).map fun c => bits / count + if c < bits % count then 1 else 0

/-- Stored indicator columns of a chunk of `k` digit bits, `2^k - 1`: digit zero is not stored.
Rust: `Chunk::indicators`. -/
def indicators (k : Nat) : Nat := 2 ^ k - 1

/-- Where a chunk of `k` bits that would start at column `s` actually starts. Rust's
`Layout::address_chunks` moves a chunk whose indicators would cross a multiple of `width` to
the next multiple of `width` (sheet padding). On an admissible layout no chunk reaches column
`width`, so this is `s` for every chunk there. -/
def padStart (s k : Nat) : Nat :=
  if width < s % width + indicators k then s + (width - s % width) % width else s

/-- `startAt s ks c` is the first column of chunk `c` when chunks of widths `ks` are placed in
list order from column `s`, each after the previous one's indicators, with the sheet padding of
`padStart`. For `c ≥ ks.length` it is the column after the last chunk. Rust:
`Layout::address_chunks`. -/
def startAt : Nat → List Nat → Nat → Nat
  | s, [], _ => s
  | s, k :: _, 0 => padStart s k
  | s, k :: ks, c + 1 => startAt (padStart s k + indicators k) ks c

/-- The read-address chunk widths of a layout ($k_c$), each list starting with
the chunk of the lowest index bits. Rust: the `ram` and `bytecode` width arguments of
`Layout::from_widths`. -/
structure ChunkWidths where
  /-- RAM word-address chunk widths, least significant first. -/
  ram : List Nat
  /-- Bytecode address chunk widths, least significant first. -/
  bytecode : List Nat
  deriving DecidableEq, Repr

/-- The chunk widths in placement order: RAM chunks, then bytecode chunks (from column 81). Rust:
the two `address_chunks` calls in `Layout::from_widths`. -/
def placementWidths (widths : ChunkWidths) : List Nat := widths.ram ++ widths.bytecode

/-- A chunk of `widths`, as its position in placement order (RAM chunks, then bytecode chunks). -/
abbrev ChunkIndex (widths : ChunkWidths) : Type := Fin (placementWidths widths).length

/-- Digit width $k_c$ of chunk `c` (placement order). -/
def chunkWidth (widths : ChunkWidths) (c : ChunkIndex widths) : Nat := (placementWidths widths)[c]

/-- First column $s_c$ of chunk `c` (placement order: RAM chunks from column `fixedColumns`
on, then bytecode chunks). Rust: `Chunk::start` of the chunks built by
`Layout::from_widths`, including its sheet padding. -/
def chunkStart (widths : ChunkWidths) (c : ChunkIndex widths) : Nat :=
  startAt fixedColumns (placementWidths widths) c

/-- Column of the stored indicator $e_{c,v}$ of digit `v` of chunk `c` (placement order),
$s_c+v-1$ for $1\le v<2^{k_c}$. Digit zero has no column. -/
def chunkColumn (widths : ChunkWidths) (c : ChunkIndex widths)
    (v : Nat) : Nat := chunkStart widths c + v - 1

/-- `v` is a stored digit of chunk `c`: $1\le v<2^{k_c}$. -/
def IsDigit (widths : ChunkWidths) (c : ChunkIndex widths)
    (v : Nat) : Prop := 1 ≤ v ∧ v < 2 ^ chunkWidth widths c

/-- RAM chunk `i` (least significant first) as a chunk index in placement order. -/
def ramChunk (widths : ChunkWidths) (i : Fin widths.ram.length) : ChunkIndex widths :=
  ⟨i, by simp only [placementWidths, List.length_append]; omega⟩

/-- Bytecode chunk `i` (least significant first) as a chunk index in placement order: it comes
after the RAM chunks. -/
def bytecodeChunk (widths : ChunkWidths) (i : Fin widths.bytecode.length) : ChunkIndex widths :=
  ⟨widths.ram.length + i, by simp only [placementWidths, List.length_append]; omega⟩

/-- The column after the last read-address chunk, including any sheet padding. Rust:
`Layout::used_columns` ("end of the last occupied column, including sheet-padding gaps"). -/
def usedColumns (widths : ChunkWidths) : Nat :=
  startAt fixedColumns (placementWidths widths) (placementWidths widths).length

/-- All used columns fit below `width`: the layout occupies one sheet. -/
def Admissible (widths : ChunkWidths) : Prop := usedColumns widths ≤ width

instance (widths : ChunkWidths) : Decidable (Admissible widths) := inferInstanceAs (Decidable (_ ≤ _))

/-- `(start, width)` of each RAM chunk, least significant first. Rust: `Layout::ram_ra`. -/
def ramChunks (widths : ChunkWidths) : List (Nat × Nat) :=
  (List.finRange widths.ram.length).map fun i => (chunkStart widths (ramChunk widths i), widths.ram[i])

/-- `(start, width)` of each bytecode chunk, least significant first.
Rust: `Layout::bytecode_ra`. -/
def bytecodeChunks (widths : ChunkWidths) : List (Nat × Nat) :=
  (List.finRange widths.bytecode.length).map fun i =>
    (chunkStart widths (bytecodeChunk widths i), widths.bytecode[i])

/-- `(start, width)` of the low and high position chunks, 3 bits each, least significant
first. `constraintChunks` ends with them (`constraintChunks_eq`), and `Protocol.laneParts` and
`Run.committedRow` read and write the position on them. -/
def posChunks : List (Nat × Nat) := [(posChunkStart 0, 3), (posChunkStart 1, 3)]

/-- `(start, width)` of every chunk in Rust's `Layout::chunks()` order, the constraint order:
bytecode chunks, RAM chunks, then the low and high position chunks (3 bits each). -/
def constraintChunks (widths : ChunkWidths) : List (Nat × Nat) :=
  bytecodeChunks widths ++ ramChunks widths ++ [(posChunkStart 0, 3), (posChunkStart 1, 3)]

/-- The constraint order ends with the position chunks. -/
theorem constraintChunks_eq (widths : ChunkWidths) :
    constraintChunks widths = bytecodeChunks widths ++ ramChunks widths ++ posChunks := rfl

/-! ## Decoding an index -/

/-- Bit `y` of a committed row; columns at or above `width` read as zero, as Rust's `bit` does
outside the row. -/
def readColumn (row : Fin width → Bool) (y : Nat) : Bool :=
  if h : y < width then row ⟨y, h⟩ else false

/-- Bit `i` of the digit of the `k`-bit chunk starting at column `s`: the parity of the stored
indicators of the digits whose bit `i` is set. The indicator of digit `j + 1` is at column
`s + j`. Rust: `parity(stored AND digit_bit_mask(i))` in `Chunk::digit_bit`. -/
def digitBit (row : Fin width → Bool) (s k i : Nat) : Bool :=
  (List.range (indicators k)).foldl
    (fun acc j => acc ^^ (readColumn row (s + j) && (j + 1).testBit i)) false

/-- The digit of the `k`-bit chunk starting at column `s`, read linearly from its digit bits.
On a one-hot chunk it is the digit whose indicator is set, and zero if none is set. -/
def digit (row : Fin width → Bool) (s k : Nat) : Nat :=
  ((List.range k).map fun i => if digitBit row s k i then 2 ^ i else 0).sum

/-- The index whose digits are read from the chunks `cs`, given as `(start, width)` pairs,
least significant first: the first chunk's digit, plus `2^k` times the rest. Rust:
`Layout::index`, which ORs digit bit `i` of a chunk into bit `from + i`. -/
def indexOf (row : Fin width → Bool) : List (Nat × Nat) → Nat
  | [] => 0
  | (s, k) :: cs => digit row s k + 2 ^ k * indexOf row cs

/-- The RAM word index of a committed row, read linearly from the RAM chunks. Rust:
`Layout::ram_index` (`crates/binary-jolt-arith/src/layout.rs::ram_index`), whose result is a
`u64`; RAM indices have at most 32 bits (`MAX_LOG_K_RAM`, `layout.rs::MAX_LOG_K_RAM`, enforced at
`layout.rs::check_domain`), so nothing is truncated there. -/
def ramIndex (widths : ChunkWidths) (row : Fin width → Bool) : Nat := indexOf row (ramChunks widths)

/-- The bytecode index of a committed row, read linearly from the bytecode chunks.
Rust: `Layout::bytecode_index`. -/
def bytecodeIndex (widths : ChunkWidths) (row : Fin width → Bool) : Nat := indexOf row
    (bytecodeChunks widths)

/-! ## Placement theorems -/

/-- Sheet padding only moves a chunk forward. -/
theorem le_padStart (s k : Nat) : s ≤ padStart s k := by
  unfold padStart; split <;> omega

/-- Every chunk start, and the end column, is at or after the placement origin `s`. -/
theorem le_startAt (s : Nat) (ks : List Nat) (c : Nat) : s ≤ startAt s ks c := by
  induction ks generalizing s c with
  | nil => simp only [startAt]; exact Nat.le_refl s
  | cons k ks ih =>
    cases c with
    | zero => exact le_padStart s k
    | succ c =>
      have h₁ := le_padStart s k
      have h₂ := ih (padStart s k + indicators k) c
      simp only [startAt]; omega

/-- A chunk's indicators end at or before the next chunk's start (or the end column). -/
theorem startAt_add_le (s : Nat) (ks : List Nat) (c : Nat) (hc : c < ks.length) :
    startAt s ks c + indicators ks[c] ≤ startAt s ks (c + 1) := by
  induction ks generalizing s c with
  | nil => simp at hc
  | cons k ks ih =>
    cases c with
    | zero => exact le_startAt _ ks 0
    | succ c =>
      simp only [List.length_cons] at hc
      exact ih _ c (by omega)

/-- Chunk starts increase with the chunk index, and the end column comes last. -/
theorem startAt_mono (s : Nat) (ks : List Nat) {c c' : Nat} (h : c ≤ c') :
    startAt s ks c ≤ startAt s ks c' := by
  induction ks generalizing s c c' with
  | nil => simp only [startAt]; exact Nat.le_refl s
  | cons k ks ih =>
    cases c with
    | zero =>
      cases c' with
      | zero => exact Nat.le_refl _
      | succ c' =>
        have := le_startAt (padStart s k + indicators k) ks c'
        simp only [startAt]; omega
    | succ c =>
      cases c' with
      | zero => omega
      | succ c' => exact ih _ (by omega)

/-- The indicators of chunk `c` end at or before every later chunk start and the end column. -/
theorem chunkStart_add_le (widths : ChunkWidths) (c : ChunkIndex widths) {c' : Nat}
    (h : c.val < c') :
    chunkStart widths c + indicators (chunkWidth widths c) ≤ startAt fixedColumns (placementWidths widths) c' :=
  (startAt_add_le _ _ c c.isLt).trans (startAt_mono _ _ h)

/-- On an admissible layout every chunk column is below `width` (the chunks fit
in the 256-column row). -/
theorem chunkColumn_lt_width (widths : ChunkWidths) (h : Admissible widths) (c : ChunkIndex widths)
    (v : Nat)
    (hv : IsDigit widths c v) : chunkColumn widths c v < width := by
  have h₁ := chunkStart_add_le widths c (c' := (placementWidths widths).length) c.isLt
  obtain ⟨hv₁, hv₂⟩ := hv
  unfold Admissible usedColumns at h
  unfold chunkColumn
  unfold indicators at h₁
  omega

/-- Different (chunk, digit) pairs give different columns, and every chunk column is at least
`fixedColumns` (chunks are disjoint and start at column 81). -/
theorem chunkColumn_injective (widths : ChunkWidths) :
    (∀ (c c' : ChunkIndex widths) (v v' : Nat), IsDigit widths c v → IsDigit widths c' v' →
        chunkColumn widths c v = chunkColumn widths c' v' → c = c' ∧ v = v') ∧
      ∀ (c : ChunkIndex widths) (v : Nat), IsDigit widths c v → fixedColumns ≤ chunkColumn widths c v := by
  have lt_of_lt : ∀ (c c' : ChunkIndex widths) (v v' : Nat), IsDigit widths c v → IsDigit widths c' v' →
      c.val < c'.val → chunkColumn widths c v < chunkColumn widths c' v' := by
    intro c c' v v' ⟨hv₁, hv₂⟩ ⟨hv₁', _⟩ hcc'
    have h₁ := chunkStart_add_le widths c hcc'
    unfold indicators at h₁
    unfold chunkColumn chunkStart at *
    omega
  refine ⟨?_, ?_⟩
  · intro c c' v v' hv hv' h
    rcases Nat.lt_trichotomy c.val c'.val with hlt | heq | hgt
    · exact absurd h (Nat.ne_of_lt (lt_of_lt c c' v v' hv hv' hlt))
    · have hc : c = c' := Fin.ext heq
      subst hc
      refine ⟨rfl, ?_⟩
      have := hv.1; have := hv'.1
      unfold chunkColumn at h
      omega
    · exact absurd h (Nat.ne_of_gt (lt_of_lt c' c v' v hv' hv hgt))
  · intro c v ⟨hv₁, _⟩
    have := le_startAt fixedColumns (placementWidths widths) c
    unfold chunkColumn chunkStart
    omega

end BinaryJoltQed.Protocol.Layout
