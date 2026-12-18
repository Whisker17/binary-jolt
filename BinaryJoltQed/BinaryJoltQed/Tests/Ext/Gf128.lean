import BinaryJoltQed.Ext.Gf128.Defs

/-!
# Xgf128 known-answer tests

`#guard` tests of the Xgf128 decoder, step and shift-and-reduce loop. Every expected value is a
literal that was computed outside Lean. The sources are:

- Accepted words: `0xc041030b` is commented as `fmul128 x6, x2, x4` in
  `crates/binary-jolt-cuda/src/device/replay/fragment/panel.rs::Program::instructions`.
  `0xc062010b` is the word of `crates/binary-jolt-trace/tests/keccak.rs::prepare` for
  `fmul128 x2, x4, x6`.
- Rejected words: `0xc000000b` has zero registers and comes from
  `crates/binary-jolt-isa/tests/golden.rs::inline_kind_query_agrees_with_word_admission`. The
  other rejected fields are those of
  `crates/binary-jolt-trace/tests/binary_multiply.rs::binary_profiles_reject_other_custom_words_and_malformed_pairs`.
- Equal register pairs: the registers and the four results come from
  `crates/binary-jolt-trace/tests/binary_multiply.rs::pair_flavours_use_pre_instruction_words_under_register_aliasing`.
- Distinct register pairs: `fmul128` and `fmacc128` with `rd = x2`, `rs1 = x4` and `rs2 = x6`. A
  Python script multiplied the operands as polynomials over `F_2` and divided the product by
  `X^128 + X^7 + X^2 + X + 1`. It also found that the step tests allow no other choice of
  operands, apart from the exchange of the two factors.
- Products: the reduction of `X^128` to `0x87` comes from
  `crates/binary-jolt-arith/src/family/binary.rs::polynomial_boundary_vectors_have_the_specified_word_order`.
  The random product is the first Rust vector in `Tests/Field.lean`.
-/

namespace BinaryJoltQed.Tests.Ext.Gf128

open BinaryJoltQed.Ext BinaryJoltQed.Ext.Gf128
open Rv64i (Reg Word)

/-- The operation and the register indices `rd`, `rs1`, `rs2` of a decoded word. -/
def fields (w : BitVec 32) : Option (Op × Nat × Nat × Nat) :=
  (decode w).map fun i => (i.op, i.rd.low.toNat, i.rs1.low.toNat, i.rs2.low.toNat)

/-- An R-type word with opcode custom-0, as Rust's test helper `binary_word` builds it. -/
def word (funct7 : BitVec 7) (funct3 : BitVec 3) (rd rs1 rs2 : Reg) : BitVec 32 :=
  RType.encode { funct7, rs2, rs1, funct3, rd, opcode := custom0 }

-- keep: (d) literal words of the Rust sources decode to the instructions their comments name
#guard fields 0xc041030b = some (.mul, 6, 2, 4)
#guard fields 0xc062010b = some (.mul, 2, 4, 6)
#guard word 0x60 0 2 4 6 = 0xc062010b
#guard fields (word 0x60 1 2 4 6) = some (.macc, 2, 4, 6)
#guard fields (word 0x60 2 2 4 6) = some (.horner, 2, 4, 6)

-- keep: (e) zero or odd registers, another function code and another opcode are not instructions
#guard fields 0xc000000b = none
#guard fields (word 0x60 0 3 4 6) = none
#guard fields (word 0x60 0 2 0 4) = none
#guard fields (word 0x60 0 2 4 31) = none
#guard fields (word 0x60 0 0 4 6) = none
#guard fields (word 0x60 3 2 4 6) = none
#guard fields (word 0x61 0 2 4 6) = none
#guard fields (0xc062010b ^^^ 0x20) = none

/-- The registers of the Rust test: `x2 = 3`, `x3 = 1`, `x4 = 5`, `x5 = 2`, `x6 = 7` and
`x7 = 4`. -/
def registers : Reg → Word := fun r =>
  if r = 2 then 3 else if r = 3 then 1 else if r = 4 then 5 else if r = 5 then 2
  else if r = 6 then 7 else if r = 7 then 4 else 0

/-- The registers `x0` to `x7` after the instruction with the given fields. -/
def after (funct3 : BitVec 3) (rd rs1 rs2 : Reg) : Option (List Word) :=
  (decode (word 0x60 funct3 rd rs1 rs2)).map fun i =>
    (List.range 8).map fun r => step i registers (BitVec.ofNat 5 r)

-- keep: (c) with equal register pairs the step uses the registers before the instruction
#guard after 0 2 2 2 = some [0, 0, 0x82, 0, 5, 2, 7, 4]
#guard after 1 4 4 6 = some [0, 0, 3, 1, 0x426, 0x18, 7, 4]
#guard after 2 2 4 2 = some [0, 0, 0x102, 2, 5, 2, 7, 4]
#guard after 2 2 2 4 = some [0, 0, 0x87, 2, 5, 2, 7, 4]

-- keep: (c) with distinct register pairs each operand comes from its own field
#guard after 0 2 4 6 = some [0, 0, 0x423, 0x1a, 5, 2, 7, 4]
#guard after 1 2 4 6 = some [0, 0, 0x420, 0x1b, 5, 2, 7, 4]

-- keep: (c) the loop reduces X^128 to 0x87 and matches a Rust product
#guard shiftReduce (1#128 <<< 127) 2 = 0x87
#guard shiftReduce 0x5f4ab522d5353bea23529b95df35e19a 0x0459e767225a5a352dd250efaa52a42e
  = 0x33685236dacf534d2543cc3bcb00841c

end BinaryJoltQed.Tests.Ext.Gf128
