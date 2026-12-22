import BinaryJoltQed.Constraints.Run.Defs.Extract.Epoch1
import BinaryJoltQed.Piop.Ports.Proofs.History
import BinaryJoltQed.Piop.Ports.Proofs.Write

/-!
# The epoch-1 scan: prefixes and the reconstructed records

The epoch-1 scan before cycle $j$ reads only the crossing rows of cycles below $j$. When the
committed increments are the reconstructed ones (`Epoch1.DeltasMatch`), the committed record
update of every cycle is the update of the reconstructed semantic records. The scan and the
extractor then coincide with their epoch-5 versions on those records, so the epoch-5 proofs
about the scan apply.

## Main results

* `Epoch1.recordIncrement_eq`: the field table of the committed update is its embedded bit.
* `Epoch1.scanWord_filter`: the scan before `j` reads only the rows of cycles below `j`.
* `Epoch1.recordDelta_eq_of_deltasMatch`: the committed update is the update of the
  reconstructed records.
* `Epoch1.scanRam_eq_of_deltasMatch`, `Epoch1.extract_eq_of_deltasMatch`: the scan and the
  extractor are the epoch-5 ones on the reconstructed records.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Piop.Ports.Epoch1
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)
open BinaryJoltQed.Rv64i (StraddleRecord Word)

/-- **The field table of the committed update** is the embedded bit of `Epoch1.recordDelta`, in
characteristic two. This is `Run.RecordIncrementEq` for crossing rows.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::verify_stream` -/
theorem recordIncrement_eq (R : Type) [CommRing R] [CharP R 2] {T : ℕ} (widths : ChunkWidths)
    (rows : List CrossingRow) (k : Fin (2 ^ logKRam widths)) (i : Fin 64) (j : Fin T) :
    recordIncrement (R := R) widths rows k i j =
      Protocol.Tables.ofBool ((recordDelta rows j.val k).getLsbD i.val) := by
  have h := wordBits_portWrite (F := R) (rows.map crossingPort) j.val k.val i.val
  rw [List.filter_map, List.map_map] at h
  exact h.symm

section Scan

variable {T : ℕ} (boolBits : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (pub : PublicRows (logKRam widths) (logKBytecode widths)) (rows : List CrossingRow)

/-- **The scan reads only earlier rows**: RAM before cycle `j` is the same when only the rows of
cycles below `j` are kept.
`crates/binary-jolt-prover/src/plane/replay.rs::ReplayEffects::apply` -/
theorem scanWord_filter (j : ℕ) :
    scanWord boolBits widths rows pub j =
      scanWord boolBits widths (rows.filter fun row => row.2.cycle < j) pub j := by
  apply history_congr
  intro l hl k
  have keep : (rows.filter fun row => row.2.cycle < j).map crossingPort =
      (rows.map crossingPort).filter fun record => record.cycle < j := by
    rw [List.filter_map]
    rfl
  simp only [scanWrite, cycleWrite, keep, portWrite_filter_lt, ite_eq_left hl]

private theorem crossingPort_writeAt (row : CrossingRow) (record : StraddleRecord)
    (kind : row.1.kind = record.kind) (base : row.2.baseWord = record.baseWord)
    (delta : row.1.kind.isStore = true → row.2.delta.getD 0 = Piop.Straddle.deltaPair record)
    {memorySize : ℕ} (index : Fin memorySize) :
    (crossingPort row).writeAt index.val = record.delta index := by
  rw [crossingPort, CommittedRecord.writeAt_ofCrossing, kind, base]
  simp only [StraddleRecord.delta, StraddleRecord.applyIncrements,
    show (0 : Word) = 0#64 from rfl, BitVec.zero_xor]
  cases store : record.kind.isStore with
  | false => simp [StraddleRecord.increment, store]
  | true =>
    have lanes : deltaLane row.2 0 = (row.2.delta.getD 0).extractLsb' 0 64 ∧
        deltaLane row.2 1 = (row.2.delta.getD 0).extractLsb' 64 64 := by
      cases h : row.2.delta <;> simp [deltaLane, h]
    rw [delta (by rw [kind, store]), Piop.Straddle.deltaPair,
      BitVec.extractLsb'_append_eq_right, BitVec.extractLsb'_append_eq_left] at lanes
    by_cases low : index.val = record.baseWord
    · simp [low, lanes.1]
    by_cases high : index.val = record.baseWord + 1
    · simp [high, lanes.2]
    have outside : ¬ (record.baseWord ≤ index.val ∧ index.val < record.baseWord + 2) := by omega
    simp [low, high, outside]

/-- **The committed update is the reconstructed one**: when every row's class straddles and every
committed increment is the reconstructed one, the committed record update of every cycle and
word is `Run.recordDelta` of the reconstructed records.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::with_port_writes` -/
theorem recordDelta_eq_of_deltasMatch (straddling : RowsStraddle rows)
    (deltas : DeltasMatch boolBits widths pub rows) {memorySize : ℕ} (cycle : ℕ)
    (index : Fin memorySize) :
    recordDelta rows cycle index =
      Run.recordDelta (records boolBits widths pub rows) cycle index := by
  unfold recordDelta portWrite Run.recordDelta StraddleRecord.recordsAt records
  rw [← List.foldl_map (f := fun r : CommittedRecord => r.writeAt index.val)
    (g := fun a b : Word => a ^^^ b)]
  apply congrArg (fun words : List Word => words.foldl (· ^^^ ·) 0)
  rw [List.filter_map, List.map_map, ← List.filterMap_eq_map, List.filterMap_filter,
    List.filter_filterMap, List.map_filterMap]
  apply List.filterMap_congr
  intro row hrow
  obtain ⟨record, hr⟩ : ∃ record, reconstruct boolBits widths pub rows row = some record := by
    unfold reconstruct
    rw [dite_eq_left (straddling row hrow)]
    exact ⟨_, rfl⟩
  have ⟨time, kind, base⟩ : record.cycle = row.2.cycle ∧ row.1.kind = record.kind ∧
      row.2.baseWord = record.baseWord := by
    rw [reconstruct, dite_eq_left (straddling row hrow)] at hr
    cases Option.some.inj hr
    exact ⟨rfl, rfl, rfl⟩
  have write := crossingPort_writeAt row record kind base
    (fun store => deltas row hrow store record hr) index
  have ptr : (crossingPort row).cycle = row.2.cycle := rfl
  by_cases hc : row.2.cycle = cycle <;>
    simp [Function.comp_def, hr, Option.filter, time, ptr, write, hc]

/-- **The epoch-1 scan is the epoch-5 scan of the reconstructed records**, under
`Epoch1.RowsStraddle` and `Epoch1.DeltasMatch`. -/
theorem scanRam_eq_of_deltasMatch (straddling : RowsStraddle rows)
    (deltas : DeltasMatch boolBits widths pub rows) (j : ℕ) (k : Fin (2 ^ logKRam widths)) :
    scanRam boolBits widths rows pub j k =
      Run.scanRam boolBits widths (records boolBits widths pub rows) pub j k := by
  unfold scanRam scanWord
  induction j with
  | zero => simp [history, Piop.Ports.Ram.ofFin, k.isLt, Run.scanRam]
  | succ j ih =>
    simp only [history, Run.scanRam, ih]
    by_cases hj : j < T
    · rw [dite_eq_left hj, ← recordDelta_eq_of_deltasMatch boolBits widths pub rows
        straddling deltas, BitVec.xor_assoc]
      simp only [scanWrite, ite_eq_left hj, cycleWrite, nativeWrite, dite_eq_left hj, recordDelta]
    · simp [scanWrite, hj]

end Scan

/-- **The epoch-1 extractor is the epoch-5 extractor of the reconstructed records**, under
`Epoch1.RowsStraddle` and `Epoch1.DeltasMatch` on the Boolean reading of the committed table.
`crates/binary-jolt-prover/src/plane/replay.rs::ReplayEffects::apply` -/
theorem extract_eq_of_deltasMatch {F : Type*} [DecidableEq F] [One F] {logT : ℕ}
    (cfg : Configuration) (widths : ChunkWidths) (bits : Fin (2 ^ logT) → Fin 256 → F)
    (rows : List CrossingRow) (pub : PublicRows (logKRam widths) (logKBytecode widths))
    (straddling : RowsStraddle rows)
    (deltas : DeltasMatch (Run.boolOf bits) widths pub rows) :
    extract cfg widths bits rows pub =
      Run.extract cfg widths bits (records (Run.boolOf bits) widths pub rows) pub := by
  funext j
  unfold extract Run.extract
  generalize j.val = n
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [stateAt, Run.stateAt, ih, cycleState, Run.cycleState, stepWithRecords,
      Run.stepWithRecords, recordDelta_eq_of_deltasMatch (Run.boolOf bits) widths pub rows
        straddling deltas]

end BinaryJoltQed.Constraints.Run.Epoch1
