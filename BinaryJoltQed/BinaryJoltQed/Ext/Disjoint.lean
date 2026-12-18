import BinaryJoltQed.Ext.Bigint.Proofs.Decode
import BinaryJoltQed.Ext.Gf128.Proofs.Decode
import BinaryJoltQed.Ext.Keccak.Proofs.Decode

/-!
# The custom instruction words are disjoint

Every word that an Xgf128, Xkeccak or Xbigint decoder accepts has the opcode custom-0. No word is
accepted by two of the decoders. `funct7` distinguishes them: it is `0x60` for Xgf128, `0x61` for
Xkeccak and `0x62` or `0x63` for Xbigint.
-/

namespace BinaryJoltQed.Ext

/-- The opcode and `funct7` fields of an Xgf128 word. -/
theorem fields_of_gf128 {w : BitVec 32} (h : (Gf128.decode w).isSome) :
    (RType.ofWord w).opcode = custom0 ∧ (RType.ofWord w).funct7 = 0x60 :=
  have h := (Gf128.decode_isSome_iff w).mp h
  ⟨h.1, h.2.1⟩

/-- The opcode and `funct7` fields of an Xkeccak word. -/
theorem fields_of_keccak {w : BitVec 32} (h : (Keccak.decode w).isSome) :
    (RType.ofWord w).opcode = custom0 ∧ (RType.ofWord w).funct7 = 0x61 := by
  obtain ⟨c, hc⟩ := Option.isSome_iff_exists.mp h
  rw [Keccak.decode_eq_some_iff.mp hc, Keccak.word_eq_encode, RType.ofWord_encode]
  exact ⟨rfl, rfl⟩

/-- The opcode and `funct7` fields of an Xbigint word. -/
theorem fields_of_bigint {w : BitVec 32} (h : (Bigint.decode w).isSome) :
    (RType.ofWord w).opcode = custom0 ∧
      ((RType.ofWord w).funct7 = 0x62 ∨ (RType.ofWord w).funct7 = 0x63) := by
  obtain ⟨c, hc⟩ := Option.isSome_iff_exists.mp h
  rw [Bigint.decode_eq_some_iff.mp hc]
  cases c with
  | mulmod m => cases m <;> decide
  | invmod m => cases m <;> decide

/-- No word is both an Xgf128 and an Xkeccak instruction. -/
theorem gf128_keccak_disjoint (w : BitVec 32) :
    ¬ ((Gf128.decode w).isSome ∧ (Keccak.decode w).isSome) := fun ⟨h, h'⟩ =>
  absurd ((fields_of_gf128 h).2.symm.trans (fields_of_keccak h').2) (by decide)

/-- No word is both an Xgf128 and an Xbigint instruction. -/
theorem gf128_bigint_disjoint (w : BitVec 32) :
    ¬ ((Gf128.decode w).isSome ∧ (Bigint.decode w).isSome) := fun ⟨h, h'⟩ =>
  (fields_of_bigint h').2.elim
    (fun h₂ => absurd ((fields_of_gf128 h).2.symm.trans h₂) (by decide))
    (fun h₂ => absurd ((fields_of_gf128 h).2.symm.trans h₂) (by decide))

/-- No word is both an Xkeccak and an Xbigint instruction. -/
theorem keccak_bigint_disjoint (w : BitVec 32) :
    ¬ ((Keccak.decode w).isSome ∧ (Bigint.decode w).isSome) := fun ⟨h, h'⟩ =>
  (fields_of_bigint h').2.elim
    (fun h₂ => absurd ((fields_of_keccak h).2.symm.trans h₂) (by decide))
    (fun h₂ => absurd ((fields_of_keccak h).2.symm.trans h₂) (by decide))

end BinaryJoltQed.Ext
