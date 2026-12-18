import BinaryJoltQed.Ext.Encoding
import CompPoly.Fields.Binary.BF128Ghash.Impl

/-!
# The Xgf128 instructions

Xgf128 adds a multiplication and two multiply-accumulate instructions on elements of `F_{2^128}`.
The field is `F_2[X] / (X^128 + X^7 + X^2 + X + 1)`, which is CompPoly's `ConcreteBF128Ghash`.
A register pair contains each element. The book describes the instructions in
`docs/book/src/04-families.md`, section "Xgf128".
-/

namespace BinaryJoltQed.Ext.Gf128

open Rv64i (Reg Word)
open BF128Ghash

/-- The three operations (`crates/binary-jolt-isa/src/binary_multiply.rs::BinaryMultiply`). -/
inductive Op
  /-- `fmul128`: `d := a * b`. -/
  | mul
  /-- `fmacc128`: `d := d + a * b`. -/
  | macc
  /-- `fhorner128`: `d := d * a + b`. -/
  | horner
  deriving DecidableEq, Repr

/-- The `funct3` field that selects the operation. -/
def Op.funct3 : Op → BitVec 3
  | .mul => 0
  | .macc => 1
  | .horner => 2

/-- The operation that a `funct3` field selects. -/
def Op.ofFunct3? (f : BitVec 3) : Option Op :=
  if f = 0 then some .mul
  else if f = 1 then some .macc
  else if f = 2 then some .horner
  else none

/-- The result of an operation. `a` and `b` are the values of `rs1` and `rs2`, and `d` is the
value of `rd` before the instruction. -/
def Op.eval : Op → (a b d : ConcreteBF128Ghash) → ConcreteBF128Ghash
  | .mul, a, b, _ => a * b
  | .macc, a, b, d => d + a * b
  | .horner, a, b, d => d * a + b

/-- A register pair: the register `low` with a nonzero even index, and the register after it.
The pairs are `(x2, x3)`, `(x4, x5)` and so on up to `(x30, x31)`. -/
structure Pair where
  /-- The register that contains the low 64 bits. -/
  low : Reg
  /-- The pair starts at a nonzero even index. -/
  valid : low ≠ 0 ∧ low.toNat % 2 = 0
  deriving DecidableEq, Repr

/-- The register that contains the high 64 bits. -/
def Pair.high (p : Pair) : Reg := p.low + 1

/-- The pair that a register field names, if the field is nonzero and even. -/
def Pair.ofReg? (r : Reg) : Option Pair :=
  if h : r ≠ 0 ∧ r.toNat % 2 = 0 then some ⟨r, h⟩ else none

/-- An Xgf128 instruction. Any two of its three pairs may be equal. -/
structure Instr where
  /-- The operation. -/
  op : Op
  /-- The pair that receives the result. -/
  rd : Pair
  /-- The pair of the first operand. -/
  rs1 : Pair
  /-- The pair of the second operand. -/
  rs2 : Pair
  deriving DecidableEq, Repr

/-- The `funct7` field of every Xgf128 instruction. -/
def funct7 : BitVec 7 := 0x60

/-- The instruction word. -/
def Instr.encode (i : Instr) : BitVec 32 :=
  RType.encode
    { funct7, rs2 := i.rs2.low, rs1 := i.rs1.low, funct3 := i.op.funct3, rd := i.rd.low,
      opcode := custom0 }

/-- The Xgf128 instruction that a word encodes. A register field that is zero or odd makes the word
invalid, `rd` included. Rust checks the opcode and the function fields in
`crates/binary-jolt-isa/src/binary_multiply.rs::BinaryMultiply`. It checks the register fields in
`crates/binary-jolt-arith/src/bytecode/lower.rs::family_row`. -/
def decode (w : BitVec 32) : Option Instr :=
  let f := RType.ofWord w
  if f.opcode = custom0 ∧ f.funct7 = funct7 then do
    let op ← Op.ofFunct3? f.funct3
    let rd ← Pair.ofReg? f.rd
    let rs1 ← Pair.ofReg? f.rs1
    let rs2 ← Pair.ofReg? f.rs2
    return { op, rd, rs1, rs2 }
  else none

/-- The 128-bit value of two 64-bit halves. -/
def pair (low high : Word) : BitVec 128 := high ++ low

/-- The low 64 bits of a 128-bit value. -/
def lowHalf (v : BitVec 128) : Word := v.extractLsb' 0 64

/-- The high 64 bits of a 128-bit value. -/
def highHalf (v : BitVec 128) : Word := v.extractLsb' 64 64

/-- The field element in a register pair. Bit `i` of the 128-bit value is the coefficient of
`X^i`. -/
def readPair (regs : Reg → Word) (p : Pair) : ConcreteBF128Ghash :=
  ofBitVec (pair (regs p.low) (regs p.high))

/-- The registers after a field element is written to a register pair. -/
def writePair (regs : Reg → Word) (p : Pair) (v : ConcreteBF128Ghash) : Reg → Word := fun r =>
  if r = p.low then lowHalf v.toBitVec
  else if r = p.high then highHalf v.toBitVec
  else regs r

/-- The value that the instruction writes to `rd`. It depends only on the registers before the
instruction, because the step reads all three pairs before it writes one. -/
def Instr.result (i : Instr) (regs : Reg → Word) : ConcreteBF128Ghash :=
  i.op.eval (readPair regs i.rs1) (readPair regs i.rs2) (readPair regs i.rd)

/-- The registers after the instruction. -/
def step (i : Instr) (regs : Reg → Word) : Reg → Word :=
  writePair regs i.rd (i.result regs)

/-! ## Shift-and-reduce multiplication -/

/-- The variables of the loop in `crates/binary-jolt-isa/src/binary_multiply.rs::gf128_product`. -/
structure LoopState where
  /-- The sum of the multiples added by earlier rounds. -/
  product : BitVec 128
  /-- The left operand times `X^k` after `k` rounds. -/
  left : BitVec 128
  /-- The right operand without its lowest `k` bits after `k` rounds. -/
  right : BitVec 128

/-- The product of `v` and `X`. If the shift drops the coefficient of `X^127`, the reduction adds
`X^7 + X^2 + X + 1`, which is `0x87`. -/
def timesX (v : BitVec 128) : BitVec 128 :=
  if v.msb then (v <<< 1) ^^^ 0x87#128 else v <<< 1

/-- One round of the loop. -/
def LoopState.next (s : LoopState) : LoopState where
  product := if s.right.getLsbD 0 then s.product ^^^ s.left else s.product
  left := timesX s.left
  right := s.right >>> 1

/-- The result of the 128 rounds of
`crates/binary-jolt-isa/src/binary_multiply.rs::gf128_product`. -/
def shiftReduce (left right : BitVec 128) : BitVec 128 :=
  (LoopState.next^[128] { product := 0, left, right }).product

end BinaryJoltQed.Ext.Gf128
