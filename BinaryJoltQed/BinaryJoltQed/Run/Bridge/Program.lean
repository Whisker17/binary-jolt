import BinaryJoltQed.Run.Bridge.Rows

/-!
# The bridge: the program of the public rows

Proofs of the bridge statements about `programOf` in `Run/Statements.lean`: `ProgramOfAligned`
(`programOf_aligned`) and `ProgramOfEncodes` (`programOf_encodes`), which says that under
`PublicRows.PcRangeFits` and `SourceRows` the public rows and `programOf` agree in both directions
(`ListsProgram` and `ProgramRows`). `ProgramOfAligned` holds by construction: `rowIndex` finds a row
only at a 4-aligned PC, and `decodeRow` returns only a candidate that passes `evenOffset`, so every
branch and `JAL` offset it lists is even. Other immediates are not checked: `programOf` can list a
`JALR` with immediate 1. `ProgramOfEncodes` follows from the row codec statements
`DecodeRowComplete` and `StoredRowOf` (`programOfEncodes_of_codec`), with the PC lemmas
`rowIndex_pc` and `pc_of_rowIndex` under `PublicRows.PcRangeFits`; with the codec proofs of
`Run/Bridge/Rows.lean` it holds outright (`programOf_encodes`).
-/

namespace BinaryJoltQed.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Protocol.Tables (PublicRows)

/-- `rowIndex` finds a row only at a 4-aligned PC. -/
theorem rowIndex_aligned {a b : ℕ} {pub : PublicRows a b} {pc : Word} {k : Fin (2 ^ b)}
    (h : rowIndex pub pc = some k) : pc.toNat % 4 = 0 := by
  unfold rowIndex at h
  split at h
  · rename_i hc
    exact hc.1
  · exact absurd h (by simp)

/-- When the PC range fits, row `k` sits at its own PC: `rowIndex` finds `k` at `pub.pc k`. -/
theorem rowIndex_pc {a b : ℕ} {pub : PublicRows a b} (hpc : pub.PcRangeFits) (k : Fin (2 ^ b)) :
    rowIndex pub (pub.pc k) = some k := by
  have h₁ := hpc.aligned
  have h₂ := hpc.fits
  have hk := k.isLt
  have hn : (pub.pc k).toNat = pub.pcBase.toNat + 4 * k.val := by
    simp only [PublicRows.pc, BitVec.toNat_add, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt (by omega : 4 * k.val < 2 ^ 64),
      Nat.mod_eq_of_lt (by omega : pub.pcBase.toNat + 4 * k.val < 2 ^ 64)]
  unfold rowIndex
  split_ifs with hc
  · congr 1
    apply Fin.ext
    simp only [hn]
    omega
  · exact absurd (by rw [hn]; omega) hc

/-- When the PC range fits, the row that `rowIndex` finds at `pc` has PC `pc`. `rowIndex pub pc`
is the checked final row of the public rows with final PC `pc`, so this is
`PublicRows.pc_finalRow` there. -/
theorem pc_of_rowIndex {a b : ℕ} {pub : PublicRows a b} (hpc : pub.PcRangeFits) {pc : Word}
    {k : Fin (2 ^ b)} (h : rowIndex pub pc = some k) : pub.pc k = pc :=
  PublicRows.pc_finalRow (pub := { pub with final := pc }) ⟨hpc.aligned, hpc.fits⟩ h

/-- **`programOf` is aligned.** For all public rows, `programOf` lists only 4-aligned PCs and
instructions whose branch or `JAL` offset is even. -/
theorem programOf_aligned : ProgramOfAligned := by
  intro a b pub lowestAddress pc i h
  simp only [programOf, Option.bind_eq_some_iff] at h
  obtain ⟨k, hk, hi⟩ := h
  split at hi
  · refine ⟨rowIndex_aligned hk, ?_⟩
    have he := (decodeRow_sound _ _ _ _ hi).1
    cases i <;> first | trivial | exact Bool.not_eq_true' _ |>.mp he
  · exact absurd hi (by simp)

/-- **`programOf` decodes the public rows, from the row codec.** For each valid row
`k`, `SourceRows` supplies an RV64I witness `i₀` with `i₀.inM = false` and `evenOffset i₀ = true`.
Both codec hypotheses use this witness. `StoredRowOf` recovers `rowOf lowestAddress (pub.pc k) i₀`
from `storedRow pub k`, and `DecodeRowComplete` ensures that `decodeRow` succeeds on that row.
The decoded instruction `i` is listed at `pub.pc k` because `rowIndex` finds `k` there
(`rowIndex_pc`). Conversely an instruction listed at `pc` comes from the row `k` that `rowIndex`
finds, whose PC is `pc` (`pc_of_rowIndex`), and its row is `storedRow pub k`, which row `k`
stores. -/
theorem programOfEncodes_of_codec (hc : DecodeRowComplete) (hr : StoredRowOf) :
    ProgramOfEncodes := by
  intro a b pub lowestAddress hpc hsrc
  constructor
  · intro k hk
    obtain ⟨i₀, hm₀, he₀, hs₀⟩ := hsrc k hk
    have hrow := hr a b pub lowestAddress k i₀ hm₀ hs₀
    obtain ⟨i, hi⟩ := Option.isSome_iff_exists.mp (hc lowestAddress (pub.pc k) i₀ hm₀ he₀)
    rw [← hrow] at hi
    refine ⟨i, ?_, ?_⟩
    · simp only [programOf, rowIndex_pc hpc k, Option.bind_some, hk, ↓reduceIte]
      exact hi
    · rw [(decodeRow_sound _ _ _ _ hi).2, hrow]
      exact hs₀
  · intro pc i h
    simp only [programOf, Option.bind_eq_some_iff] at h
    obtain ⟨k, hk, hi⟩ := h
    split at hi
    · rename_i hv
      have hpck := pc_of_rowIndex hpc hk
      obtain ⟨i₀, hm₀, _, hs₀⟩ := hsrc k hv
      refine ⟨k, hpck, ?_⟩
      rw [← hpck, (decodeRow_sound _ _ _ _ hi).2, hr a b pub lowestAddress k i₀ hm₀ hs₀]
      exact hs₀
    · exact absurd hi (by simp)

/-- **`programOf` decodes the public rows.** When the PC range fits and every valid row is a
source row, the public rows and `programOf` agree in both directions. -/
theorem programOf_encodes : ProgramOfEncodes :=
  programOfEncodes_of_codec decodeRow_complete storedRow_of

end BinaryJoltQed.Run
