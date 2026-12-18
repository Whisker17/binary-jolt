import BinaryJoltQed.Constraints.Run.Proofs.Basic

/-!
# Used and spare columns

The position and address digits fit in the used columns, and an honest row leaves the
remaining columns clear.
-/

namespace BinaryJoltQed.Constraints.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Rv64i.StraddleRecord (recordsAt)
open BinaryJoltQed.Bytecode (Configuration BytecodeRow BaseWords SourceParts Variant stores)
open BinaryJoltQed.Protocol (boolTable wordOf laneParts)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

open Protocol.Layout

/-- Count a predicate on a list by summing its counts in the fibers of a bounded index. -/
theorem filter_length_by_index {α : Type} {T : ℕ} (l : List α) (index : α → ℕ)
    (bound : ∀ a ∈ l, index a < T) (p : α → Bool) :
    (l.filter p).length = ∑ j ∈ Finset.range T,
      ((l.filter fun a => index a == j).filter p).length := by
  induction l with
  | nil => simp
  | cons a l ih =>
    have ha := bound a (by simp)
    have step (j : ℕ) :
        (((a :: l).filter fun b => index b == j).filter p).length =
          ((l.filter fun b => index b == j).filter p).length +
            if index a = j then (p a).toNat else 0 := by
      by_cases e : index a = j <;> cases h : p a <;> simp [e, h]
    rw [Finset.sum_congr rfl (fun j _ => step j), Finset.sum_add_distrib,
      ← ih (fun b hb => bound b (by simp [hb])), Finset.sum_ite_eq, ite_eq_left (Finset.mem_range.mpr ha)]
    cases h : p a <;> simp [h]

/-- The length of a filtered range is the sum of its indicators. -/
theorem filter_range_count (T : ℕ) (p : ℕ → Bool) :
    ((List.range T).filter p).length = ∑ j ∈ Finset.range T, (p j).toNat := by
  induction T with
  | zero => simp
  | succ T ih =>
    rw [List.range_succ, List.filter_append, List.length_append, ih, Finset.sum_range_succ]
    cases h : p T <;> simp [h]

/-- The fixed columns and every stored indicator lie below the end of placement. -/
theorem fixed_le_used (widths : ChunkWidths) : 81 ≤ usedColumns widths :=
  le_startAt _ _ _

/-- Both position digits and the address chunks end within the used columns. -/
theorem chunk_end_le {widths : ChunkWidths} {c : ℕ × ℕ}
    (hc : c ∈ constraintChunks widths) :
    c.1 + indicators c.2 ≤ usedColumns widths := by
  rw [constraintChunks, List.mem_append] at hc
  rcases hc with addr | pos
  · rw [List.mem_append, or_comm, ← List.mem_append] at addr
    obtain ⟨i, rfl⟩ := Run.mem_addressChunks addr
    exact chunkStart_add_le widths i i.isLt
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at pos
    rcases pos with rfl | rfl <;> exact le_trans (by decide) (fixed_le_used widths)

/-- An honest row leaves the entire spare suffix clear. -/
theorem committed_spare (widths : ChunkWidths) (k : ℕ) (parts : SourceParts) (c : Fin 256)
    (spare : usedColumns widths ≤ c.val) : Run.committedRow widths k parts c = false := by
  have bound := (fixed_le_used widths).trans spare
  have clear (cs : List (ℕ × ℕ)) (sub : ∀ d ∈ cs, d ∈ constraintChunks widths) (x : ℕ) :
      c.val ∉ Run.chunkColumns cs x := by
    intro mem
    obtain ⟨d, hd, v, _, hv, e⟩ := Run.mem_chunkColumns mem
    have endBound := chunk_end_le (sub d hd)
    unfold indicators at endBound
    omega
  have hp := clear posChunks (fun d hd => by simp [constraintChunks_eq, hd]) parts.pos.toNat
  have hr := clear (ramChunks widths) (fun d hd => by simp [constraintChunks, hd]) parts.ramIndex.toNat
  have hb := clear (bytecodeChunks widths) (fun d hd => by simp [constraintChunks, hd]) k
  unfold posChunks at hp
  simp [Run.committedRow, shouldBranchColumn, jalrLowBitColumn, keysDifferColumn, hp, hr, hb,
    show ¬ c.val < 64 by omega, show c.val ≠ 64 by omega, show c.val ≠ 65 by omega,
    show c.val ≠ 80 by omega]

end BinaryJoltQed.Constraints.Run
