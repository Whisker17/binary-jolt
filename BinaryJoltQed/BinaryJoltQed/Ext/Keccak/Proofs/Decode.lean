import BinaryJoltQed.Ext.Encoding
import BinaryJoltQed.Ext.Keccak.Defs

/-!
# The Xkeccak decoder and port tables

`decode_eq_some_iff` proves that the decoder accepts exactly the four listed words.
`symbolicPort_eq` proves that the two port tables agree under `Call.position`.
-/

namespace BinaryJoltQed.Ext.Keccak

/-- Distinct instructions have distinct words. -/
theorem word_injective : Function.Injective Call.word := by
  intro c d
  cases c <;> cases d <;> decide

/-- The decoder accepts a word as instruction `c` exactly when the word is the word of `c`. -/
theorem decode_eq_some_iff {w : BitVec 32} {c : Call} : decode w = some c ↔ w = c.word := by
  constructor
  · intro h
    exact (beq_iff_eq.mp (List.find?_some (p := fun c : Call => c.word == w) h)).symm
  · rintro rfl
    cases c <;> decide

/-- Decoding the word of an instruction returns the instruction. -/
@[simp] theorem decode_word (c : Call) : decode c.word = some c := decode_eq_some_iff.mpr rfl

/-- The fields of every instruction word: `funct7` is `0x61`, `funct3` is the index of the
instruction and the register fields are zero. -/
theorem word_eq_encode (c : Call) :
    c.word = RType.encode
      { funct7 := 0x61, rs2 := 0, rs1 := 0, funct3 := BitVec.ofNat 3 c.ctorIdx, rd := 0,
        opcode := custom0 } := by
  cases c <;> decide

/-- The symbolic port `s` is the port at `Call.position` in the order of `rs1`, `rs2` and `rd`. -/
theorem symbolicPort_eq (c : Call) (s : SymbolicPort) :
    c.symbolicPort s = c.ports[c.position s]? := by
  cases c <;> cases s <;> rfl

/-- Two symbolic names never refer to the same position. -/
theorem position_injective (c : Call) : Function.Injective c.position := by
  intro s t
  cases c <;> cases s <;> cases t <;> decide

end BinaryJoltQed.Ext.Keccak
