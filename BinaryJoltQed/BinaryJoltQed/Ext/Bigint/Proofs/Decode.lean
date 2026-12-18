import BinaryJoltQed.Ext.Encoding
import BinaryJoltQed.Ext.Bigint.Defs

/-!
# The Xbigint decoder and moduli

`decode_eq_some_iff` proves that the decoder accepts exactly the ten listed words.
`toNat_words` proves that the words stored by Rust are the five moduli.
-/

namespace BinaryJoltQed.Ext.Bigint

/-- The position of a modulus in `crates/binary-jolt-xbigint/src/lib.rs::MODULI`. -/
def Modulus.slot : Modulus → ℕ
  | .secp256k1Base => 0
  | .secp256k1Scalar => 1
  | .p256Base => 2
  | .p256Scalar => 3
  | .bn254Base => 4

/-- The index of an instruction, as in
`crates/binary-jolt-xbigint/src/lib.rs::BigintFlavour::index`: twice the slot of the modulus, plus
one for `INVMOD`. -/
def Call.index : Call → ℕ
  | .mulmod m => 2 * m.slot
  | .invmod m => 2 * m.slot + 1

/-- `Modulus.all` lists the moduli by slot. -/
theorem getElem?_all (m : Modulus) : Modulus.all[m.slot]? = some m := by
  cases m <;> rfl

/-- The words that Rust stores represent the modulus. -/
theorem toNat_words (m : Modulus) : toNat m.words = m.value := by
  cases m <;> decide

/-- Every modulus is larger than 1 and smaller than `2^256`. -/
theorem Modulus.value_bounds (m : Modulus) : 1 < m.value ∧ m.value < 2 ^ 256 := by
  cases m <;> decide

/-- The fields of every instruction word. The index selects `funct7` and `funct3`, and the register
fields are zero. -/
theorem word_eq_encode (c : Call) :
    c.word = RType.encode
      { funct7 := BitVec.ofNat 7 (0x62 + c.index / 8), rs2 := 0, rs1 := 0,
        funct3 := BitVec.ofNat 3 (c.index % 8), rd := 0, opcode := custom0 } := by
  cases c with
  | mulmod m => cases m <;> decide
  | invmod m => cases m <;> decide

/-- The decoder accepts a word as instruction `c` exactly when the word is the word of `c`. -/
theorem decode_eq_some_iff {w : BitVec 32} {c : Call} : decode w = some c ↔ w = c.word := by
  constructor
  · intro h
    exact (beq_iff_eq.mp (List.find?_some (p := fun c : Call => c.word == w) h)).symm
  · rintro rfl
    cases c with
    | mulmod m => cases m <;> decide
    | invmod m => cases m <;> decide

/-- Decoding the word of an instruction returns the instruction. -/
@[simp] theorem decode_word (c : Call) : decode c.word = some c := decode_eq_some_iff.mpr rfl

/-- Distinct instructions have distinct words. -/
theorem word_injective : Function.Injective Call.word := fun c d h =>
  Option.some.inj ((decode_word c).symm.trans ((congrArg decode h).trans (decode_word d)))

end BinaryJoltQed.Ext.Bigint
