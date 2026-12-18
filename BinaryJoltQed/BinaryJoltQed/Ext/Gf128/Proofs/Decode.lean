import BinaryJoltQed.Ext.Gf128.Defs

/-!
# The Xgf128 decoder

`decode_eq_some_iff` proves that the decoder accepts exactly the words that `Instr.encode`
produces. `decode_isSome_iff` states the accepted words by their fields.
-/

namespace BinaryJoltQed.Ext.Gf128

open Rv64i (Reg)

/-- `Op.ofFunct3?` inverts `Op.funct3`. -/
theorem Op.ofFunct3?_eq_some_iff {f : BitVec 3} {op : Op} :
    Op.ofFunct3? f = some op ↔ f = op.funct3 := by
  cases op <;> revert f <;> decide

/-- `Pair.ofReg?` returns the pair whose low register is the given one. -/
theorem Pair.ofReg?_eq_some_iff {r : Reg} {p : Pair} : Pair.ofReg? r = some p ↔ r = p.low := by
  unfold Pair.ofReg?
  constructor
  · intro h
    split at h
    · cases h; rfl
    · cases h
  · rintro rfl
    split
    · rfl
    · exact absurd p.valid ‹_›

/-- The decoder accepts a word as instruction `i` exactly when the word is the encoding of `i`. -/
theorem decode_eq_some_iff {w : BitVec 32} {i : Instr} : decode w = some i ↔ w = i.encode := by
  constructor
  · intro h
    simp only [decode] at h
    split at h
    case isFalse => cases h
    case isTrue hf =>
    simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, Op.ofFunct3?_eq_some_iff,
      Pair.ofReg?_eq_some_iff, Option.pure_def, Option.some.injEq] at h
    obtain ⟨op, hop, rd, hrd, rs1, hrs1, rs2, hrs2, rfl⟩ := h
    rw [← RType.encode_ofWord w]
    simp only [Instr.encode, ← hop, ← hrd, ← hrs1, ← hrs2, ← hf.1, ← hf.2]
  · rintro rfl
    simp [decode, Instr.encode, Op.ofFunct3?_eq_some_iff.mpr rfl, Pair.ofReg?_eq_some_iff.mpr rfl]

/-- Decoding the word of an instruction returns the instruction. -/
@[simp] theorem decode_encode (i : Instr) : decode i.encode = some i := decode_eq_some_iff.mpr rfl

/-- Distinct instructions have distinct words. -/
theorem encode_injective : Function.Injective Instr.encode := fun i j h =>
  Option.some.inj ((decode_encode i).symm.trans ((congrArg decode h).trans (decode_encode j)))

/-- The fields of every accepted word: opcode custom-0, `funct7 = 0x60`, `funct3` at most 2 and
three nonzero even registers. No other word is accepted. -/
theorem decode_isSome_iff (w : BitVec 32) :
    (decode w).isSome ↔
      (RType.ofWord w).opcode = 0x0b ∧ (RType.ofWord w).funct7 = 0x60 ∧
        (RType.ofWord w).funct3.toNat ≤ 2 ∧
          ∀ r ∈ [(RType.ofWord w).rd, (RType.ofWord w).rs1, (RType.ofWord w).rs2],
            r ≠ 0 ∧ r.toNat % 2 = 0 := by
  constructor
  · intro h
    obtain ⟨i, hi⟩ := Option.isSome_iff_exists.mp h
    rw [decode_eq_some_iff.mp hi]
    simp only [Instr.encode, RType.ofWord_encode]
    refine ⟨rfl, rfl, ?_, ?_⟩
    · cases i.op <;> decide
    · simpa using ⟨i.rd.valid, i.rs1.valid, i.rs2.valid⟩
  · rintro ⟨h0, h7, h3, hr⟩
    obtain ⟨op, hop⟩ : ∃ op : Op, (RType.ofWord w).funct3 = op.funct3 := by
      generalize (RType.ofWord w).funct3 = f at h3
      have : f = 0 ∨ f = 1 ∨ f = 2 := by revert f; decide
      rcases this with rfl | rfl | rfl
      exacts [⟨.mul, rfl⟩, ⟨.macc, rfl⟩, ⟨.horner, rfl⟩]
    simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at hr
    refine Option.isSome_iff_exists.mpr
      ⟨⟨op, ⟨_, hr.1⟩, ⟨_, hr.2.1⟩, ⟨_, hr.2.2⟩⟩, decode_eq_some_iff.mpr ?_⟩
    refine (RType.encode_ofWord w).symm.trans (congrArg RType.encode ?_)
    generalize RType.ofWord w = f at *
    obtain ⟨a, b, c, d, e, g⟩ := f
    cases h0; cases h7; cases hop
    rfl

end BinaryJoltQed.Ext.Gf128
