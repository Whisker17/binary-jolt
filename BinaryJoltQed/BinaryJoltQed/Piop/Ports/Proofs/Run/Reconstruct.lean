import BinaryJoltQed.Constraints.Run.Defs.Tables.Epoch1
import BinaryJoltQed.Constraints.Run.Proofs.Scan
import BinaryJoltQed.Piop.Ports.Proofs.Run.Scan

/-!
# Reconstructed crossing records

A crossing row whose class straddles always has a semantic record. Its old words are the scan
before its cycle, which reads only earlier rows, so the record never depends on its own
committed increment. When the chunks are one-hot, the scan is the RAM history of the tables, so
the reconstructed old words are the RAM words of the table state before the cycle and the store
source is the cycle's `RdPreValue`: these are the memory equalities of `StraddleRecord.Agrees`
without any premise about the row. When a semantic record projects to the row and its own old
words and source are those, reconstruction returns its committed part.

## Main results

* `Epoch1.reconstruct_isSome`: every straddling row has a record.
* `Epoch1.reconstruct_filter`: reconstruction reads only the rows of earlier cycles.
* `Epoch1.reconstruct_project`: reconstruction inverts the projection.
* `Epoch1.scanAgreesWithHistory`: the epoch-1 scan is the RAM history of the tables.
* `Epoch1.reconstruct_agrees_memory`: the old words and the store source agree with the tables.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Protocol (boolTable wordOf)
open BinaryJoltQed.Protocol.Layout (ChunkWidths constraintChunks ramIndex)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode wordBit)
open BinaryJoltQed.Run.Sound (ramAt ramAt_zero ramAt_succ sum_prefix_succ)

variable {T : ℕ} (boolBits : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (pub : PublicRows (logKRam widths) (logKBytecode widths)) (rows : List CrossingRow)

/-- Every row whose class straddles has a reconstructed record. -/
theorem reconstruct_isSome (straddling : RowsStraddle rows) (row : CrossingRow)
    (hrow : row ∈ rows) : (reconstruct boolBits widths pub rows row).isSome := by
  simp [reconstruct, straddling row hrow]

/-- **Reconstruction is not circular**: the record of a row is the same when only the rows of
strictly earlier cycles are kept. It depends neither on the row's own $\Delta$ nor on any row of
its cycle or later.
`crates/binary-jolt-prover/src/plane/replay.rs::ReplayEffects::apply` -/
theorem reconstruct_filter (row : CrossingRow) :
    reconstruct boolBits widths pub rows row =
      reconstruct boolBits widths pub (rows.filter fun other => other.2.cycle < row.2.cycle)
        row := by
  unfold reconstruct
  rw [scanWord_filter boolBits widths pub rows row.2.cycle]

/-- **Reconstruction inverts the projection**: if a semantic record's old words are the scan
before its cycle and, for a store, its source is the cycle's `RdPreValue`, then the row of its
public class and its projection reconstructs to its committed part.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_record` -/
theorem reconstruct_project (family : Piop.Straddle.Family) (record : StraddleRecord)
    (oldLow : record.oldLow = scanWord boolBits widths rows pub record.cycle record.baseWord)
    (oldHigh :
      record.oldHigh = scanWord boolBits widths rows pub record.cycle (record.baseWord + 1))
    (source : record.kind.isStore = true →
      record.source = rdPreAt boolBits widths pub record.cycle) :
    reconstruct boolBits widths pub rows (record.pair, Piop.Straddle.project family record) =
      some record.committed := by
  unfold reconstruct
  split
  · change some { record with
      oldLow := scanWord boolBits widths rows pub record.cycle record.baseWord
      oldHigh := scanWord boolBits widths rows pub record.cycle (record.baseWord + 1)
      source := if record.kind.isStore then rdPreAt boolBits widths pub record.cycle else 0 } =
      some record.committed
    rw [← oldLow, ← oldHigh, StraddleRecord.committed]
    by_cases store : record.kind.isStore = true
    · simp only [ite_eq_left store, ← source store]
    · simp only [ite_eq_right store]
  · rename_i h
    exact (h record.straddling).elim

/-- One-hot chunks select the same native store in the table and in the scan. -/
private theorem nativeWrite_bit (j : Fin T)
    (hot : ∀ c ∈ constraintChunks widths, Protocol.Tables.OneHot (boolBits j) c.1 c.2)
    (k : Fin (2 ^ logKRam widths)) (i : Fin 64) :
    Protocol.Tables.ramRa widths (boolTable boolBits) k j *
        Protocol.Tables.store widths (boolTable boolBits) pub j *
        Protocol.Tables.incTable (boolTable boolBits) i j =
      wordBit (nativeWrite boolBits widths pub j.val k.val) i := by
  obtain ⟨hk, fetch⟩ := Protocol.bytecodeRowSelected_bytecodeIndex (R := ZMod 2) widths boolBits j
    (fun c hc => hot c (by simp [constraintChunks, hc]))
  have store : Protocol.Tables.store widths (boolTable boolBits) pub j =
      Protocol.Tables.ofBool (storesAt boolBits widths pub j) := by
    unfold Protocol.Tables.store storesAt
    rw [dite_eq_left hk]
    exact fetch _
  have inc : Protocol.Tables.incTable (boolTable boolBits) i j =
      wordBit (incWord boolBits j) i := by
    rw [incWord_eq boolBits widths, Protocol.laneParts, wordBit, Protocol.getLsbD_boolWord]
    exact Protocol.Tables.column_ofBool boolBits j _
  have sel : Protocol.Tables.ramRa widths (boolTable boolBits) k j =
      if k.val = ramIndex widths (boolBits j) then 1 else 0 :=
    Protocol.Tables.ramRa_oneHot widths boolBits j
      (fun c hc => hot c (by simp [constraintChunks, hc])) k
  rw [sel, store, inc, nativeWrite, dite_eq_left j.isLt]
  by_cases he : k.val = ramIndex widths (boolBits j) <;>
    cases storesAt boolBits widths pub j <;>
    simp [he, wordBit, Protocol.Tables.ofBool,
      show ramIndex widths (boolBits j) = k.val ↔ k.val = ramIndex widths (boolBits j) from eq_comm]

/-- At each prefix the native history and the committed updates sum to the scanned bit. -/
private theorem scanRam_bit
    (hot : ∀ j, ∀ c ∈ constraintChunks widths, Protocol.Tables.OneHot (boolBits j) c.1 c.2)
    (k : Fin (2 ^ logKRam widths)) (i : Fin 64) (n : ℕ) (hn : n ≤ T) :
    ramAt widths (boolTable boolBits) pub k i n +
      (∑ l : Fin T, (if l.val < n then 1 else 0) * recordIncrement widths rows k i l) =
        wordBit (scanRam boolBits widths rows pub n k) i := by
  induction n with
  | zero =>
    simp [ramAt_zero, Protocol.Tables.initialRam, scanRam, scanWord, Piop.Ports.Epoch1.history,
      Piop.Ports.Ram.ofFin, k.isLt]
  | succ n ih =>
    have lt : n < T := hn
    rw [ramAt_succ _ _ _ _ _ _ lt, sum_prefix_succ, dite_eq_left lt, add_add_add_comm,
      ih lt.le, nativeWrite_bit boolBits widths pub ⟨n, lt⟩ (hot _), recordIncrement_eq]
    simp only [scanRam, scanWord, Piop.Ports.Epoch1.history, scanWrite, ite_eq_left lt,
      Piop.Ports.Epoch1.cycleWrite, recordDelta, wordBit, BitVec.getLsbD_xor,
      Protocol.Tables.ofBool_xor]

/-- **The epoch-1 scan is the RAM history of the tables**: on one-hot chunks, the word of
`Epoch1.ramVal` before each cycle is `Epoch1.scanRam`, the read word is `Epoch1.scanRead` and the
final word is `Epoch1.scanFinal`. This is `Run.ScanAgreesWithHistory` for crossing rows, and it
holds for every list of rows.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::output_expression` -/
theorem scanAgreesWithHistory
    (oneHot : ∀ j, ∀ c ∈ Protocol.Layout.constraintChunks widths,
      Protocol.Tables.OneHot (boolBits j) c.1 c.2) :
    (∀ (k : Fin (2 ^ logKRam widths)) (j : Fin T),
      Protocol.wordOf (fun i => ramVal widths (Protocol.boolTable boolBits) rows pub k i j) =
        scanRam boolBits widths rows pub j.val k) ∧
    (∀ j : Fin T,
      Protocol.wordOf (fun i => ramRead widths (Protocol.boolTable boolBits) rows pub i j) =
        scanRead boolBits widths rows pub j) ∧
    ∀ k : Fin (2 ^ logKRam widths),
      Protocol.wordOf
          (fun i => ramFinal (T := T) widths (Protocol.boolTable boolBits) rows pub k i) =
        scanFinal boolBits widths rows pub k := by
  have bits := scanRam_bit boolBits widths pub rows oneHot
  have history (k : Fin (2 ^ logKRam widths)) (j : Fin T) :
      wordOf (fun i => ramVal widths (boolTable boolBits) rows pub k i j) =
        scanRam boolBits widths rows pub j.val k := by
    apply Run.Sound.wordOf_eq_of_bits
    intro i
    rw [ramVal, Run.Sound.ramVal_eq_ramAt]
    exact bits k i j.val j.isLt.le
  refine ⟨history, fun j => ?_, fun k => ?_⟩
  · obtain ⟨hk, sel⟩ := Protocol.ramWordSelected_ramIndex (R := ZMod 2) widths boolBits j
      (fun c hc => oneHot j c (by simp [constraintChunks, hc]))
    change ∀ k, Protocol.Tables.ramRa widths (boolTable boolBits) k j = _ at sel
    simp only [scanRead, dite_eq_left hk, ramRead, sel, ite_mul, one_mul, zero_mul,
      Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
    exact history _ j
  · apply Run.Sound.wordOf_eq_of_bits
    intro i
    have final := bits k i T le_rfl
    rw [Run.Sound.sum_prefix_of_le _ le_rfl] at final
    rw [ramFinal, Run.Sound.ramFinal_eq_ramAt]
    exact final

/-- **Reconstructed records agree with the tables' memory**: on one-hot chunks, the old words of a
reconstructed record are the RAM words of the table state before its cycle at the base word and
the next word, and a store's source is the `RdPreValue` of the cycle's base words. No premise
about the row is needed.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
theorem reconstruct_agrees_memory
    (oneHot : ∀ j, ∀ c ∈ Protocol.Layout.constraintChunks widths,
      Protocol.Tables.OneHot (boolBits j) c.1 c.2)
    (row : CrossingRow) (record : StraddleRecord)
    (hrecord : reconstruct boolBits widths pub rows row = some record)
    (j : Fin T) (hj : record.cycle = j.val) :
    (∀ k : Fin (2 ^ logKRam widths), k.val = record.baseWord →
      (tableState rows boolBits widths pub j).ram k = record.oldLow) ∧
    (∀ k : Fin (2 ^ logKRam widths), k.val = record.baseWord + 1 →
      (tableState rows boolBits widths pub j).ram k = record.oldHigh) ∧
    (record.kind.isStore = true →
      record.source = (laneBase rows boolBits widths pub j).rdPreValue) := by
  unfold reconstruct at hrecord
  split at hrecord
  · cases Option.some.inj hrecord
    change row.2.cycle = j.val at hj
    have history := (scanAgreesWithHistory boolBits widths pub rows oneHot).1
    refine ⟨fun k hk => ?_, fun k hk => ?_, fun store => ?_⟩
    · exact (history k j).trans (by simp only [scanRam, hk, ← hj, Piop.Straddle.Projected.lift])
    · exact (history k j).trans (by simp only [scanRam, hk, ← hj, Piop.Straddle.Projected.lift])
    · change row.1.kind.isStore = true at store
      simp only [Piop.Straddle.Projected.lift, ite_eq_left store, hj, rdPreAt, dite_eq_left j.isLt, laneBase]
  · contradiction

end BinaryJoltQed.Constraints.Run.Epoch1
