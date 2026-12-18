import BinaryJoltQed.Machine

/-!
# The fields of a custom instruction word

`RType` splits a 32-bit instruction word into the six fields of the RISC-V R-type format.
Every Xgf128, Xkeccak and Xbigint instruction uses this format with the opcode `custom0`.
The book gives the encodings in `docs/book/src/guide/guests.md`, section "Precompile calls".
-/

namespace BinaryJoltQed.Ext

open Rv64i (Reg)

/-- The six R-type fields, from the most significant bits of the word to the least significant. -/
structure RType where
  /-- Bits 31 to 25. -/
  funct7 : BitVec 7
  /-- Bits 24 to 20. -/
  rs2 : Reg
  /-- Bits 19 to 15. -/
  rs1 : Reg
  /-- Bits 14 to 12. -/
  funct3 : BitVec 3
  /-- Bits 11 to 7. -/
  rd : Reg
  /-- Bits 6 to 0. -/
  opcode : BitVec 7
  deriving DecidableEq, Repr

/-- The custom-0 opcode of the RISC-V base opcode map. -/
def custom0 : BitVec 7 := 0x0b

/-- The instruction word with the given fields. -/
def RType.encode (f : RType) : BitVec 32 :=
  f.funct7 ++ f.rs2 ++ f.rs1 ++ f.funct3 ++ f.rd ++ f.opcode

/-- The fields of an instruction word. -/
def RType.ofWord (w : BitVec 32) : RType where
  funct7 := w.extractLsb' 25 7
  rs2 := w.extractLsb' 20 5
  rs1 := w.extractLsb' 15 5
  funct3 := w.extractLsb' 12 3
  rd := w.extractLsb' 7 5
  opcode := w.extractLsb' 0 7

/-- Splitting an assembled word returns its fields. -/
@[simp] theorem RType.ofWord_encode (f : RType) : ofWord f.encode = f := by
  obtain ⟨a, b, c, d, e, g⟩ := f
  simp only [ofWord, encode, RType.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    (ext i hi; simp only [BitVec.getElem_extractLsb', BitVec.getLsbD_append]; grind)

/-- Assembling the fields of a word returns the word. -/
@[simp] theorem RType.encode_ofWord (w : BitVec 32) : (ofWord w).encode = w := by
  ext i hi
  simp only [ofWord, encode, ← BitVec.getLsbD_eq_getElem, BitVec.getLsbD_append,
    BitVec.getLsbD_extractLsb']
  grind

/-- Distinct fields give distinct words. -/
theorem RType.encode_injective : Function.Injective RType.encode :=
  Function.LeftInverse.injective ofWord_encode

end BinaryJoltQed.Ext
