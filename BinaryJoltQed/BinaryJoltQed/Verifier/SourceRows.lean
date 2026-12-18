import BinaryJoltQed.Verifier.Admit
import BinaryJoltQed.Run.Bridge.Rows

/-!
# Completeness of the source-row checker

`sourceRowsCheck` decides `Run.SourceRows` (`sourceRowsCheck_iff`): it accepts every program
whose valid rows are rows of source instructions with even offsets, which are the rows Rust's
lowering produces (`BytecodeRow::from_source`,
`crates/binary-jolt-arith/src/bytecode/row.rs::from_source`).
The proof uses the row codec facts `Run.decodeRow_sound`, `Run.decodeRow_complete` and
`Run.storedRow_of` of `Run/Bridge/Rows.lean`. This file is separate from
`Admit.lean` so that admission does not import the whole-run statements.
-/

namespace BinaryJoltQed.Verifier

open Protocol Tables

variable {a b : Nat} (la : BitVec 64) (pub : PublicRows a b)

/-- The source-row checker decides `Run.SourceRows`. For the converse of
`sourceRowsCheck_sound`, a valid row stores the row of some source instruction, which
`storedRow` reads back (`Run.storedRow_of`) and `decodeRow` decodes (`Run.decodeRow_complete`).
The decoded instruction need not be the source one, but it has an even offset and the same row
(`Run.decodeRow_sound`). -/
theorem sourceRowsCheck_iff : sourceRowsCheck la pub = true ↔ Run.SourceRows la pub := by
  refine ⟨sourceRowsCheck_sound la pub, fun h => ?_⟩
  rw [sourceRowsCheck, Nat.all_eq_finRange_all, List.all_eq_true]
  intro k _
  simp only [Fin.eta, sourceRowAt]
  by_cases hv : pub.valid k = true
  · obtain ⟨i₀, hm₀, he₀, hs₀⟩ := h k hv
    rw [hv, Bool.not_true, Bool.false_or, Run.storedRow_of _ _ pub la k i₀ hm₀ hs₀]
    obtain ⟨i, hi⟩ := Option.isSome_iff_exists.mp (Run.decodeRow_complete la (pub.pc k) i₀ hm₀ he₀)
    obtain ⟨he, hr⟩ := Run.decodeRow_sound _ _ _ _ hi
    rw [hi]
    simp only [Bool.and_eq_true, decide_eq_true_eq]
    exact ⟨he, (storesRowAt_iff pub k _).2 (hr ▸ hs₀)⟩
  · simp [hv]

end BinaryJoltQed.Verifier
