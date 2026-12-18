import BinaryJoltQed.Run.Statements

/-!
# The bridge: the row codec

Proofs of the row-codec bridge statements of `Run/Statements.lean`: `DecodeRowSound`
(`decodeRow_sound`), `DecodeRowComplete` (`decodeRow_complete`) and `StoredRowOf` (`storedRow_of`).
`storedRow` inverts the public encoding `StoresRow`, and `decodeRow` selects a preimage under
`rowOf` with an even offset. Because `rowOf` is not injective, that preimage need not be the
instruction that was lowered: decoding the row of `FENCE` returns `LUI x0, 0`, which has the same
row.

* `decodeRow_sound : DecodeRowSound`: `decodeRow` returns a candidate that passes its own check.
* `decodeRow_complete : DecodeRowComplete`: every RV64I instruction is among the candidates of
  its own row (`mem_candidates`), so `decodeRow` finds one when the offset is even.
* `storedRow_of : StoredRowOf`: a public row that stores a row of `rowOf` reads back as that
  row (`storedRow_eq`, for every row with the metadata and PCs of `rowOf`, `rowOf_fields`).

The bit-level facts behind `mem_candidates` are that `candidates` undoes the immediate
encodings of `rowOf`: `setWidth_sext`, `extractLsb'_upper` and core's
`BitVec.setWidth_setWidth_of_le`.
-/

namespace BinaryJoltQed.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Bytecode (BytecodeRow)
open BinaryJoltQed.Protocol (StoresRow)
open BinaryJoltQed.Protocol.Tables (PublicRows)

/-! ## The immediate encodings -/

/-- Sign extension to 64 bits followed by truncation to the original width is the identity. -/
theorem setWidth_sext {n : ℕ} (h : n ≤ 64) (x : BitVec n) : (sext x).setWidth n = x := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp [sext, BitVec.getLsbD_signExtend, hi]
  omega

/-- Bits 12–31 of the `LUI`/`AUIPC` immediate `upper x` are `x`. -/
theorem extractLsb'_upper (x : BitVec 20) : (upper x).extractLsb' 12 20 = x := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have h32 : 12 + i < 20 + 12 := by omega
  have h64 : (12 + i < 64) = True := by simp; omega
  rw [BitVec.getLsbD_extractLsb', upper, BitVec.getLsbD_signExtend, BitVec.getLsbD_append]
  simp [hi, h32, h64]

/-! ## `decodeRow` -/

/-- Every RV64I instruction is among the candidates of its own row: `candidates` reads each
operand back from where `rowOf` puts it. -/
theorem mem_candidates (lowestAddress pc : Word) (i : Instr) (hm : i.inM = false) :
    i ∈ candidates lowestAddress (rowOf lowestAddress pc i) := by
  simp only [candidates, List.mem_append, List.mem_map]
  cases i with
  | mulDiv | mulDivW => cases hm
  | branch operation =>
    simp [rowOf, sourceRow, setWidth_sext (show 13 ≤ 64 by decide)]
    cases operation <;> simp
  | load operation | store operation | opImm operation =>
    simp [rowOf, sourceRow, setWidth_sext (show 12 ≤ 64 by decide)]
    cases operation <;> simp
  | shiftImm operation | shiftImmW operation =>
    simp [rowOf, sourceRow]
    cases operation <;> simp
  | op operation | opW operation =>
    simp [rowOf]
    cases operation <;> simp [sourceRow]
  | _ => simp [rowOf, sourceRow, extractLsb'_upper,
      setWidth_sext (show 21 ≤ 64 by decide), setWidth_sext (show 12 ≤ 64 by decide)]

/-- **`DecodeRowSound`.** `decodeRow` returns a candidate with an even offset whose row is the
row it decoded. -/
theorem decodeRow_sound : DecodeRowSound := by
  intro lowestAddress pc row i h
  have := List.find?_some h
  simpa using this

/-- **`DecodeRowComplete`.** `decodeRow` succeeds on the row of every RV64I instruction with an
even offset, since that instruction is a candidate of its row (`mem_candidates`). -/
theorem decodeRow_complete : DecodeRowComplete := by
  intro lowestAddress pc i hm hi
  exact List.find?_isSome.mpr ⟨i, mem_candidates lowestAddress pc i hm, by simp [hi]⟩

/-! ## `storedRow` -/

/-- The first element of `l` equal to `q` is `q`, when `q ∈ l`. -/
theorem find?_eq_some_of_eq {α : Type*} {l : List α} {q : α} (hq : q ∈ l) {p : α → Bool}
    (hp : ∀ x, p x = true ↔ x = q) : l.find? p = some q := by
  obtain ⟨r, hr⟩ :=
    Option.isSome_iff_exists.mp (List.find?_isSome.mpr ⟨q, hq, (hp q).mpr rfl⟩)
  rw [hr, (hp r).mp (List.find?_some hr)]

/-- `indicatorName` of the indicator of a register name below 32 is that name. -/
theorem indicatorName_eq {x : BitVec 8} (hx : x.toNat < 32) {f : Fin (2 ^ 5) → Bool}
    (hf : ∀ u, f u = decide (u.val = x.toNat)) : indicatorName f = x := by
  unfold indicatorName
  rw [find?_eq_some_of_eq (q := (⟨x.toNat, hx⟩ : Fin (2 ^ 5))) (List.mem_finRange _)
    (fun u => by simp [hf, Fin.ext_iff])]
  exact BitVec.eq_of_toNat_eq (by simp)

/-- **`storedRow` inverts `StoresRow`.** A public row that stores a row with the metadata and
PCs of `rowOf` (no exit, mode or tag, PC $\mathrm{pc}_k$, fall-through $\mathrm{pc}_k+4$) reads
back as that row. -/
theorem storedRow_eq {a b : ℕ} {pub : PublicRows a b} {k : Fin (2 ^ b)} {row : BytecodeRow}
    (hs : StoresRow pub k row) (he : row.exit = false) (hm : row.mode = none)
    (ht : row.tag = none) (hpc : row.pc = pub.pc k) (hft : row.fallThroughPc = pub.pc k + 4) :
    storedRow pub k = row := by
  obtain ⟨q, v, hq, hv, hsel⟩ := hs.variant
  have hvar : (List.finRange (2 ^ 6)).find? (pub.variant k) = some q :=
    find?_eq_some_of_eq (List.mem_finRange q) fun u => by simp [hsel]
  cases row
  simp only at he hm ht hpc hft hv
  subst he hm ht hpc hft hv
  unfold storedRow
  rw [hvar, Option.bind_some, hq, hs.imm, hs.pcImm, indicatorName_eq hs.rs1_lt hs.rs1,
    indicatorName_eq hs.rs2_lt hs.rs2, indicatorName_eq hs.rd_lt hs.rd]
  rfl

/-- `rowOf` sets no exit, mode or tag, the PC it is given, and the fall-through PC four bytes
on. This describes today's public projection, which leaves the mode of an M row unset; the
metadata theorem of the configured lowering is not stated here. -/
theorem rowOf_fields (lowestAddress pc : Word) (i : Instr) :
    (rowOf lowestAddress pc i).exit = false ∧ (rowOf lowestAddress pc i).mode = none ∧
      (rowOf lowestAddress pc i).tag = none ∧ (rowOf lowestAddress pc i).pc = pc ∧
      (rowOf lowestAddress pc i).fallThroughPc = pc + 4 := by
  obtain ⟨imm, v, rs1, rs2, rd, e⟩ := Protocol.rowOf_eq_sourceRow lowestAddress pc i
  rw [e]
  exact ⟨rfl, rfl, rfl, rfl, rfl⟩

/-- **`StoredRowOf`.** A public row that stores the row of an instruction at its own PC reads
back as that row. -/
theorem storedRow_of : StoredRowOf := by
  intro a b pub lowestAddress k i _ hs
  obtain ⟨he, hm, ht, hpc, hft⟩ := rowOf_fields lowestAddress (pub.pc k) i
  exact storedRow_eq hs he hm ht hpc hft

end BinaryJoltQed.Run
