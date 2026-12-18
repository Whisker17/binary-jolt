import BinaryJoltQed.Protocol.Catalogue.Ids

/-!
# Runtime inputs of the executable layer

The data the executable reads from its input file, in runtime representations, with no Mathlib:
the committed rows as one byte array in Rust's `BitsRow` layout (`Committed`), the public rows as
word and mask arrays with the public I/O in Rust's sparse form (`PublicData`;
`crates/jolt-program/src/preprocess/public_io.rs::PublicIoMemory`,
`crates/jolt-program/src/preprocess/public_io.rs::PublicMemorySegment`), the chunk widths as two
lists (`Widths`), the verifier's points and challenges (`Points`), and all of them together with
the input words as sparse (index, word) pairs (`Inputs`;
`crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::input_words`), with the guarded
readers `rd64`, `Committed.word` and `Committed.bit` and the unguarded bit readers `bitOf` and
`flagOf`. `Exec/Bridge.lean` reads each of them as the spec's object and states when the runtime
inputs stand for an `EvalContext`.

This module imports only the generated id enums of `Protocol/Catalogue/Ids.lean` (which import
Lean core), for the challenge families of `Points`. It imports no Mathlib, so that the readers
can move with the kernels.

Within the ranges each reader states, an out-of-range read returns zero, so that no read crosses
a row or wraps a `USize` offset:

- `rd64 a i`: the little-endian word at byte offset `i`;
- `Committed.word c j w`: word `w` of cycle `j`, and `Committed.bit c j y`: column `y` of cycle
  `j`, zero at columns 256 and above;
- `bitOf m q`, `flagOf f q`: bit `q` of a 64-bit mask and of an 8-bit flag byte, by a shift and
  a mask. These have no guard: callers pass `q < 64` and `q < 8`, and outside those ranges the
  shift wraps (`bitOf 1 64` is `true`).
-/

namespace BinaryJoltQed.Exec

open Protocol

/-! ## Readers -/

theorem rd64_off {a : ByteArray} {i : USize} {k : Nat} (hk : k < 8) (h : i.toNat + 8 ≤ a.size) :
    (i + USize.ofNat k).toNat < a.size := by
  rw [USize.toNat_add]
  have h1 := USize.toNat_ofNat_le (n := k)
  exact Nat.lt_of_le_of_lt (Nat.mod_le _ _) (by omega)

/-- The little-endian 64-bit word at byte offset `i`, zero out of bounds. -/
@[inline] def rd64 (a : ByteArray) (i : USize) : UInt64 :=
  if h : i.toNat + 8 ≤ a.size then
    (a.uget i (by omega)).toUInt64 |||
    ((a.uget (i + USize.ofNat 1) (rd64_off (by decide) h)).toUInt64 <<< 8) |||
    ((a.uget (i + USize.ofNat 2) (rd64_off (by decide) h)).toUInt64 <<< 16) |||
    ((a.uget (i + USize.ofNat 3) (rd64_off (by decide) h)).toUInt64 <<< 24) |||
    ((a.uget (i + USize.ofNat 4) (rd64_off (by decide) h)).toUInt64 <<< 32) |||
    ((a.uget (i + USize.ofNat 5) (rd64_off (by decide) h)).toUInt64 <<< 40) |||
    ((a.uget (i + USize.ofNat 6) (rd64_off (by decide) h)).toUInt64 <<< 48) |||
    ((a.uget (i + USize.ofNat 7) (rd64_off (by decide) h)).toUInt64 <<< 56)
  else 0

/-- Bit `q` of a 64-bit mask, by a shift and a mask; callers pass `q < 64`. -/
@[inline] def bitOf (m : UInt64) (q : Nat) : Bool := (m >>> q.toUInt64) &&& 1 == 1

/-- Bit `q` of a flag byte; callers pass `q < 8`. -/
@[inline] def flagOf (f : UInt8) (q : Nat) : Bool := bitOf f.toUInt64 q

/-! ## Committed rows -/

/-- The committed rows as Rust stores them (`BitsRow = [u64; 4]`,
`crates/binary-jolt-arith/src/layout.rs::ROW_WORDS`,
`crates/binary-jolt-arith/src/layout.rs::BitsRow`): a row has 256 columns (`SHEET_COLUMNS`,
`layout.rs::SHEET_COLUMNS`) in four words, with column `y` at bit `y % 64` of word `y / 64`. The
transparent opening writes each row as its four words, little-endian, 32 bytes per cycle
(`crates/binary-jolt-prover/src/commitment/transparent.rs::write_canonical`). -/
structure Committed where
  /-- The bytes, cycle-major. -/
  words : ByteArray

/-- Word `w` of cycle `j`; zero unless `w < 4` and the word lies inside the array and below
`USize.size`, so that no read crosses into the next row or wraps a `USize` offset. -/
def Committed.word (c : Committed) (j w : Nat) : UInt64 :=
  if w < 4 ∧ 32 * j + 8 * w + 8 ≤ c.words.size ∧ 32 * j + 8 * w + 8 ≤ USize.size then
    rd64 c.words (USize.ofNat (32 * j + 8 * w))
  else 0

/-- Column `y` of cycle `j`; columns at or above `Layout.width = 256` read as zero, as the spec's
`Tables.column` does. -/
def Committed.bit (c : Committed) (j y : Nat) : Bool :=
  if y < 256 then bitOf (c.word j (y / 64)) (y % 64) else false

/-! ## Public I/O -/

/-- A public I/O segment: `words` at the consecutive RAM word indices from `start` (Rust's
`PublicMemorySegment`, `crates/jolt-program/src/preprocess/public_io.rs::PublicMemorySegment`). -/
structure IoSegment where
  /-- The RAM word index of the first word (`start_index`). -/
  start : Nat
  /-- The words. -/
  words : Array UInt64
  deriving Inhabited

/-- The public I/O memory in Rust's sparse form (`PublicIoMemory`,
`crates/jolt-program/src/preprocess/public_io.rs::PublicIoMemory`): `IoMask` is the interval
`[maskStart, maskEnd)` of RAM word indices (`io_mask_start`, `io_mask_end`), and `ValIo` holds the
words of the segments, zero elsewhere. Nothing here orders or bounds the fields: Rust's
`validate_io` (`crates/binary-jolt-verifier/src/public/io.rs::validate_io`) rejects a mask start
after its end, and the caller of `Inputs` supplies `maskStart ≤ maskEnd` as a premise
(`PublicData.Sized` in `Exec/Bridge.lean`). -/
structure IoMemory where
  /-- The first word index inside the mask. -/
  maskStart : Nat
  /-- The first word index past the mask. -/
  maskEnd : Nat
  /-- The segments. -/
  segments : Array IoSegment
  deriving Inhabited

/-- The XOR of the words `v e` of the entries `e` at index `ix e = k`, zero when there is none. With
distinct indices it reads the one word at `k`. Cost: one pass over `l`, with one call of `ix` and
one index comparison per entry, and one call of `v` and one XOR per entry at index `k`. -/
def xorWordAt {β : Type} (ix : β → Nat) (v : β → UInt64) (l : List β) (k : Nat) : UInt64 :=
  l.foldr (fun e x => if ix e = k then v e ^^^ x else x) 0

/-- The words of the segments with their RAM word indices, as (word, index) pairs in segment
order. Cost: $O(S+W)$ for $S$ segments and $W$ words. -/
def IoMemory.entries (io : IoMemory) : List (UInt64 × Nat) :=
  io.segments.toList.flatMap fun s => s.words.toList.zipIdx s.start

/-- The `ValIo` word at RAM word index `k`: the XOR of the segment words placed at `k`, zero when
there is none. When no two segments share an index this is Rust's `word_at`
(`crates/binary-jolt-verifier/src/public/io.rs::word_at`). Rust's `val_io`
(`public/io.rs::val_io`, `public/io.rs::val_io_with_first_segment`) first checks the geometry
through `validate_io` (`public/io.rs::validate_io`), rejecting mask ends out of order or past
the $2^a$ RAM words and a segment that runs past them, and checks that the bit point has six
coordinates; on the inputs those checks accept, its value is the
extension of `wordAt` over the $2^a$ indices, which `valIoEval_eq` proves Lean's `valIoEval`
computes. The extension reads only the words below $2^a$, so where Rust rejects a segment that
runs past $2^a$, Lean's value uses its in-domain words. Cost: $O(S+W)$ per read, through
`entries`. -/
def IoMemory.wordAt (io : IoMemory) (k : Nat) : UInt64 := xorWordAt Prod.snd Prod.fst io.entries k

/-! ## Public rows -/

/-- The runtime public rows: plain words and selector masks, `2^b` bytecode rows, `2^a` initial RAM
words and the sparse public I/O. A selector field is a mask whose bit `q` is the spec's indicator
at `q`. The file carries no `pc` or `ft` column: the spec derives both from `pcBase` and the row
index (`PublicRows.pc`, `PublicRows.ft`), and Rust's padding rows are default rows
(`crates/binary-jolt-arith/src/bytecode/table.rs::with_rows_for_test`). -/
structure PublicData where
  /-- `pc_base`. -/
  pcBase : UInt64
  /-- `Imm` by row. -/
  imm : Array UInt64
  /-- `PCImm` by row. -/
  pcImm : Array UInt64
  /-- The `Variant` mask (64 bits) by row. -/
  variant : Array UInt64
  /-- The `ShiftKind` mask (8 bits) by row. -/
  shiftKind : Array UInt64
  /-- The `AccessKind` mask (16 bits) by row. -/
  accessKind : Array UInt64
  /-- The `KeyKind` mask (8 bits) by row. -/
  keyKind : Array UInt64
  /-- The `Rs1Ra` register selector mask (32 bits) by row. -/
  rs1Ra : Array UInt64
  /-- The `Rs2Ra` register selector mask (32 bits) by row. -/
  rs2Ra : Array UInt64
  /-- The `RdWa` register selector mask (32 bits) by row. -/
  rdWa : Array UInt64
  /-- Bit 0 `Branch`, bit 1 `Store`, bit 2 `Valid`, by row. -/
  flags : Array UInt8
  /-- $M_0$ by RAM word. -/
  initialRam : Array UInt64
  /-- The public I/O memory, which gives `IoMask` and `ValIo`. -/
  io : IoMemory
  /-- The entry PC. -/
  entry : UInt64
  /-- The final PC. -/
  final : UInt64

/-! ## Layout, points and inputs -/

/-- The read-address chunk widths, least significant first, as plain lists (the spec's
`Layout.ChunkWidths`, which `Exec/Bridge.lean` relates them to). -/
structure Widths where
  /-- RAM word-address chunk widths. -/
  ram : List Nat
  /-- Bytecode address chunk widths. -/
  bytecode : List Nat
  deriving DecidableEq, Repr

/-- The RAM word-address exponent $a$, the sum of the RAM chunk widths (Rust `log_K_ram`). -/
def Widths.logKRam (w : Widths) : Nat := w.ram.sum

/-- The bytecode row-address exponent $b$, the sum of the bytecode chunk widths (Rust
`log_K_bytecode`). -/
def Widths.logKBytecode (w : Widths) : Nat := w.bytecode.sum

/-- The verifier's points and challenges at runtime: points as arrays, low variable first;
challenge families as functions on the generated challenge ids. The file carries a value for
each modelled challenge id (`ChallengeId.modelled`) and the decoder sets the others to zero, the
value `ChallengeId.value` gives them. `μ` has one entry per chunk of
`Layout.constraintChunks`. -/
structure Points (F : Type) where
  /-- $\theta=X$. -/
  θ : F
  /-- The outer point $\tau$. -/
  τ : Array F
  /-- The row coordinates $\rho_1$ of the outer point. -/
  ρ₁ : Array F
  /-- The cycle coordinates $r_1$ of the outer point. -/
  r₁ : Array F
  /-- The slot point $x$. -/
  x : Array F
  /-- The `router.cycles` cycle point $r_3$. -/
  r₃ : Array F
  /-- The output-check address vector $\tau_{\rm out}$. -/
  τOut : Array F
  /-- The RAM address point $a_{\rm ram}$. -/
  aRam : Array F
  /-- The `memory.read` cycle point $r_4$. -/
  r₄ : Array F
  /-- The `memory.value` cycle point $r_5$. -/
  r₅ : Array F
  /-- The bytecode address point $a_{\rm bc}$. -/
  aBc : Array F
  /-- The `reduce.cycles` cycle point $r_6$. -/
  r₆ : Array F
  /-- The lane coefficient $c_A$. -/
  laneA : F
  /-- The lane coefficient $c_B$. -/
  laneB : F
  /-- The register read coefficients. -/
  γRead : RegistersReadChallenge → F
  /-- The RAM protection coefficient $\gamma$ of `memory.read`. -/
  γProtect : F
  /-- The RAM value coefficients. -/
  γRamVal : RamValChallenge → F
  /-- The bytecode read-address coefficients. -/
  γBc : BytecodeChallenge → F
  /-- The RAM address product coefficients. -/
  γRamRa : RamRaChallenge → F
  /-- The committed-functional coefficients. -/
  δ : BitsReductionChallenge → F
  /-- The mirror coefficients, one per chunk of `Layout.constraintChunks`. -/
  μ : Array F

/-- Everything the executable reads from the input file. The route tensor is not among them: the
executable computes it with `Routes.canonical` (see `RoutesAre`). -/
structure Inputs (F : Type) where
  /-- The trace exponent $t$. -/
  logT : Nat
  /-- The read-address chunk widths. -/
  widths : Widths
  /-- The lowest RAM byte address. -/
  lowestAddress : UInt64
  /-- The committed rows. -/
  committed : Committed
  /-- The public rows. -/
  pub : PublicData
  /-- `CheckedInputs::input_words`
  (`crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::input_words`): the nonzero
  input words as (RAM word index, word) pairs, in Rust in increasing index order. -/
  inputWords : Array (UInt64 × UInt64)
  /-- `ProtectedWords::ranges` (`common/src/protected_words.rs::ProtectedWords::ranges`): the
  protected RAM word intervals $[s,e)$. -/
  protectedWords : List (Nat × Nat)
  /-- The points and challenges. -/
  points : Points F

/-- The input word at RAM word index `k`: the XOR of the input words at `k`, zero when there is
none. Rust's input words have distinct indices
(`crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::input_words`), so this is the one
word at `k`. Cost: $O(W)$ per read for $W$ input words. -/
def Inputs.inputWordAt {F : Type} (inp : Inputs F) (k : Nat) : UInt64 :=
  xorWordAt (fun e => e.1.toNat) Prod.snd inp.inputWords.toList k

end BinaryJoltQed.Exec
