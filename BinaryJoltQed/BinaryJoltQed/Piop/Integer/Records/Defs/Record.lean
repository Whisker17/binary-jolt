import BinaryJoltQed.Cycle.Obligations

/-!
# The M records of the integer argument and their views

An M record carries the operands, the destination word, one advice word, a bit position and three
flags of one RV64M cycle (`crates/binary-jolt-arith/src/integer/rv64m.rs::Record`). The integer
equations of an opcode class do not read the record's words directly: they read *views*, which
truncate a word to the class width, complement it under a sign, or split the advice word at the
position (`crates/binary-jolt-arith/src/integer/view.rs::ViewKind`). The concatenated views form
the record's logical bits, the bits that the integer argument commits.

## Main definitions

* `MOpcode`: the thirteen RV64M opcodes, `Rv64i.MulDivOp ⊕ Rv64i.MulDivWOp`, with their width,
  shape and ISA result `MOpcode.eval`.
* `MRecord`: an M record, and `MRecord.ofCycle`, the record of a cycle with its advice word.
* `MCycle`, `MCycle.record`: an active M cycle and its record.
* `RecordWord`, `RecordFlag`, `ViewKind`, `ViewKind.value`: the views of a record.
* `splitPacked`: Rust's split of the advice word into the quotient and the gap at the position.
* `dummyRecord`: the public padding record of each opcode.

## Main statements

This file states no theorems. The statements are in `Piop/Integer/Records/Statements.lean`.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open BinaryJoltQed.Bytecode

/-- **The thirteen RV64M opcodes**: the eight 64-bit multiplications and divisions, then the five
32-bit ones. `crates/binary-jolt-arith/src/integer/rv64m.rs::MOpcode` -/
abbrev MOpcode := Rv64i.MulDivOp ⊕ Rv64i.MulDivWOp

/-- The position of an opcode in `MOpcode::ALL`, the program-digest order MUL, MULH, MULHSU,
MULHU, DIV, DIVU, REM, REMU, MULW, DIVW, DIVUW, REMW, REMUW. It is also the catalog order of the
classes (`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::catalog_counts`).
`crates/binary-jolt-arith/src/integer/rv64m.rs::MOpcode::ALL` -/
def MOpcode.index : MOpcode → Fin 13
  | .inl .mul => 0
  | .inl .mulh => 1
  | .inl .mulhsu => 2
  | .inl .mulhu => 3
  | .inl .div => 4
  | .inl .divu => 5
  | .inl .rem => 6
  | .inl .remu => 7
  | .inr .mulw => 8
  | .inr .divw => 9
  | .inr .divuw => 10
  | .inr .remw => 11
  | .inr .remuw => 12

/-- The thirteen opcodes in `MOpcode.index` order. -/
def MOpcode.all : List MOpcode :=
  [.inl .mul, .inl .mulh, .inl .mulhsu, .inl .mulhu, .inl .div, .inl .divu, .inl .rem,
    .inl .remu, .inr .mulw, .inr .divw, .inr .divuw, .inr .remw, .inr .remuw]

/-- The width $w$ of an opcode's operands: 64 for the 64-bit opcodes and 32 for the W forms.
`crates/binary-jolt-arith/src/integer/rv64m.rs::MOpcode::width` -/
def MOpcode.width : MOpcode → ℕ
  | .inl _ => 64
  | .inr _ => 32

/-- The eight shapes of integer equations; each W opcode shares the shape of its 64-bit form.
`crates/binary-jolt-arith/src/integer/rv64m.rs::Shape` -/
inductive Shape
  | mul
  | mulhu
  | mulh
  | mulhsu
  | divu
  | remu
  | div
  | rem
  deriving DecidableEq, Repr

/-- The shape of an opcode. `crates/binary-jolt-arith/src/integer/rv64m.rs::MOpcode::shape` -/
def MOpcode.shape : MOpcode → Shape
  | .inl .mul => .mul
  | .inl .mulh => .mulh
  | .inl .mulhsu => .mulhsu
  | .inl .mulhu => .mulhu
  | .inl .div => .div
  | .inl .divu => .divu
  | .inl .rem => .rem
  | .inl .remu => .remu
  | .inr .mulw => .mul
  | .inr .divw => .div
  | .inr .divuw => .divu
  | .inr .remw => .rem
  | .inr .remuw => .remu

/-- The result that the ISA defines for an opcode on two source words, with the zero-divisor
and overflow rules and the 32-bit sign extension of the W forms (`Rv64i.MulDivOp.eval`,
`Rv64i.MulDivWOp.eval`). -/
def MOpcode.eval : MOpcode → Rv64i.Word → Rv64i.Word → Rv64i.Word :=
  Sum.elim Rv64i.MulDivOp.eval Rv64i.MulDivWOp.eval

/-- **An M record.** The source words, the full 64-bit destination word after the write, the
advice word $W$ (only its low $w$ bits are committed), the position $k$ (`PosLo`/`PosHi`), and the
zero-divisor, overflow and keys-differ flags.
`crates/binary-jolt-arith/src/integer/rv64m.rs::Record` -/
structure MRecord where
  /-- The first source word. -/
  rs1 : Rv64i.Word
  /-- The second source word. -/
  rs2 : Rv64i.Word
  /-- The destination word after the write. -/
  rd : Rv64i.Word
  /-- The advice word $W$. -/
  advice : Rv64i.Word
  /-- The position $k$, below 64 on a trace. -/
  position : Fin 64
  /-- The zero-divisor flag $z$. -/
  zeroDivisor : Bool
  /-- The signed-division overflow flag. -/
  overflow : Bool
  /-- The comparison's keys-differ flag $K$. -/
  keysDiffer : Bool

/-- **The record of a cycle.** The cycle's source and destination words, its position byte, and
its flags in the source columns that Rust's M encoder writes: the zero-divisor flag in
`ShouldBranch`, the overflow flag in `JalrLowBit` and the keys-differ flag in `KeysDiffer`
(`crates/binary-jolt-arith/src/integer/view.rs::RecordFlag::field`). The advice word is a
committed word with no cycle column; it is an argument.
`crates/binary-jolt-arith/src/integer/rv64m.rs::Record` -/
def MRecord.ofCycle (base : BaseWords) (parts : SourceParts) (advice : Rv64i.Word)
    (hPosition : parts.pos.toNat < 64) : MRecord where
  rs1 := base.rs1Value
  rs2 := base.rs2Value
  rd := base.rdWriteValue
  advice := advice
  position := ⟨parts.pos.toNat, hPosition⟩
  zeroDivisor := parts.shouldBranch
  overflow := parts.jalrLowBit
  keysDiffer := parts.keysDiffer

/-- **An active M cycle**: its bytecode row, its base words and source parts, the record's
advice word, and the bound on its position byte from the cycle obligations
(`Rv64i.Obligations`). -/
structure MCycle where
  /-- The bytecode row. -/
  row : BytecodeRow
  /-- The base words. -/
  base : BaseWords
  /-- The source parts. -/
  parts : SourceParts
  /-- The advice word. -/
  advice : Rv64i.Word
  /-- The position byte is below 64. -/
  position_lt : parts.pos.toNat < 64

/-- The record of an active M cycle. -/
def MCycle.record (cycle : MCycle) : MRecord :=
  MRecord.ofCycle cycle.base cycle.parts cycle.advice cycle.position_lt

/-- The four words of a record. `crates/binary-jolt-arith/src/integer/view.rs::RecordWord` -/
inductive RecordWord
  | rs1
  | rs2
  | rd
  | advice
  deriving DecidableEq, Repr

/-- The three flags of a record. `crates/binary-jolt-arith/src/integer/view.rs::RecordFlag` -/
inductive RecordFlag
  | zeroDivisor
  | overflow
  | keysDiffer
  deriving DecidableEq, Repr

/-- A word of a record, as a natural number below $2^{64}$. -/
def MRecord.word (record : MRecord) : RecordWord → ℕ
  | .rs1 => record.rs1.toNat
  | .rs2 => record.rs2.toNat
  | .rd => record.rd.toNat
  | .advice => record.advice.toNat

/-- A flag of a record. -/
def MRecord.flag (record : MRecord) : RecordFlag → Bool
  | .zeroDivisor => record.zeroDivisor
  | .overflow => record.overflow
  | .keysDiffer => record.keysDiffer

/-- The low $w$ bits of a word. `crates/binary-jolt-arith/src/integer.rs::Width::truncate` -/
def truncate (width value : ℕ) : ℕ :=
  value % 2 ^ width

/-- The sign of a word at width $w$: bit $w - 1$.
`crates/binary-jolt-arith/src/integer.rs::Width::sign` -/
def signOf (width value : ℕ) : Bool :=
  value.testBit (width - 1)

/-- **The split of the advice word at the position $k$**: the quotient $\lfloor \bar W / 2^k
\rfloor$ and the gap $\bar W \bmod 2^k$ of the truncated word $\bar W$, and $(0, 0)$ when
$k \ge w$. `crates/binary-jolt-arith/src/integer/view.rs::split_packed` -/
def splitPacked (width advice position : ℕ) : ℕ × ℕ :=
  if width ≤ position then (0, 0)
  else (truncate width advice / 2 ^ position, truncate width advice % 2 ^ position)

/-- **The views of a record** that a class's forms read.
`crates/binary-jolt-arith/src/integer/view.rs::ViewKind` -/
inductive ViewKind
  /-- A word truncated to the width. -/
  | word (word : RecordWord)
  /-- A word complemented when another word is negative, then truncated. -/
  | complement (word sign : RecordWord)
  /-- The tagged magnitude encoding. The magnitude is the unsigned low part plus the sign bit.
  `crates/binary-jolt-arith/src/integer/view.rs::ViewKind` -/
  | tagged (word : RecordWord)
  /-- A flag, one bit. -/
  | flag (flag : RecordFlag)
  /-- The quotient of the packed advice word. -/
  | quotient
  /-- The gap of the packed advice word, with the zero-divisor flag at bit $w - 1$. -/
  | gapWithZero
  deriving DecidableEq, Repr

/-- The number of bits of a view: one for a flag and $w$ otherwise.
`crates/binary-jolt-arith/src/integer/view.rs::ViewKind::width` -/
def ViewKind.bitWidth (width : ℕ) : ViewKind → ℕ
  | .flag _ => 1
  | .word _ | .complement .. | .tagged _ | .quotient | .gapWithZero => width

/-- **The value of a view on a record** at width $w$.
* `word X`: $X \bmod 2^w$.
* `complement X S`: $X \oplus (2^{64} - 1)$ when $S$ is negative at width $w$, else $X$, then
  truncated.
* `tagged X`: $X \oplus (2^{w-1} - 1)$ when $X$ is negative, else $X$, then truncated.
* `flag f`: $0$ or $1$.
* `quotient`, `gapWithZero`: the two parts of `splitPacked`, the gap with $z$ at bit $w - 1$.
`crates/binary-jolt-arith/src/integer/view.rs::ViewKind::value` -/
def ViewKind.value (width : ℕ) (record : MRecord) : ViewKind → ℕ
  | .word source => truncate width (record.word source)
  | .complement source sign =>
      truncate width
        (if signOf width (record.word sign) then record.word source ^^^ (2 ^ 64 - 1)
        else record.word source)
  | .tagged source =>
      let value := record.word source
      truncate width (if signOf width value then value ^^^ (2 ^ (width - 1) - 1) else value)
  | .flag source => if record.flag source then 1 else 0
  | .quotient => (splitPacked width record.advice.toNat record.position).1
  | .gapWithZero =>
      (splitPacked width record.advice.toNat record.position).2 |||
        (if record.zeroDivisor then 2 ^ (width - 1) else 0)

/-- **The public padding record of an opcode**: Rust's honest record on the zero operands
(`crates/binary-jolt-arith/src/integer/rv64m.rs::MOpcode::dummy`, spec section 3.4). Its keys
are equal and its position is zero.
* multiplications: every field zero;
* `DIVU` and `DIVUW`: quotient $m - 1$ sign-extended (all ones), remainder zero, $z = 1$;
* `REMU` and `REMUW`: remainder zero, quotient advice $m - 1$, $z = 1$;
* `DIV` and `DIVW`: quotient all ones, remainder advice zero, $z = 1$, no overflow;
* `REM` and `REMW`: everything zero except $z = 1$.
`crates/binary-jolt-arith/src/integer/encoding.rs::Recipe::encode` -/
def dummyRecord (op : MOpcode) : MRecord :=
  let zero : MRecord :=
    { rs1 := 0, rs2 := 0, rd := 0, advice := 0, position := 0, zeroDivisor := false,
      overflow := false, keysDiffer := false }
  match op.shape with
  | .mul | .mulhu | .mulh | .mulhsu => zero
  | .divu => { zero with rd := BitVec.allOnes 64, zeroDivisor := true }
  | .remu => { zero with advice := BitVec.ofNat 64 (2 ^ op.width - 1), zeroDivisor := true }
  | .div => { zero with rd := BitVec.allOnes 64, zeroDivisor := true }
  | .rem => { zero with zeroDivisor := true }

end BinaryJoltQed.Piop.Integer.Records
