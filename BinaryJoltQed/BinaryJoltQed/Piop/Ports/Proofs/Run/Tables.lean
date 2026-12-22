import BinaryJoltQed.Constraints.Run.Defs.Routes.Epoch1
import BinaryJoltQed.Piop.Ports.Proofs.Run.Scan

/-!
# Epoch-1 tables and entries on the reconstructed records

When every row's class straddles and every committed increment is the reconstructed one, the
committed update tables are the record update tables of the reconstructed records. Every table,
entry and route defined from the committed updates is then its epoch-5 counterpart on those
records. The epoch-5 soundness proofs therefore apply unchanged once `Epoch1.DeltasMatch` holds,
and the crossing value check is what establishes it.

## Main results

* `Epoch1.recordIncrement_eq_of_deltasMatch`, `Epoch1.familyCount_eq`: the update and count
  tables.
* `Epoch1.history_eq_of_deltasMatch`, `Epoch1.laneBase_eq_of_deltasMatch`,
  `Epoch1.laneWitness_eq_of_deltasMatch`, `Epoch1.tableState_eq_of_deltasMatch`: the RAM history,
  the base words, the lane witness and the table state.
* `Epoch1.ramAccess_iff`, `Epoch1.outputsAgree_iff`, `Epoch1.protectionHolds_iff`,
  `Epoch1.laneRowsHold_iff`, `Epoch1.integerRecordsHold_iff`,
  `Epoch1.routedWitnessIdentity_iff`: the entries and the routed witness.
* `Epoch1.straddleRecordsHold_records`: the crossing entry gives `Run.StraddleRecordsHold` of
  the reconstructed records.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

section Reconstructed

variable {T : ℕ} (boolBits : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (pub : PublicRows (logKRam widths) (logKBytecode widths)) (rows : List CrossingRow)
  (straddling : RowsStraddle rows) (deltas : DeltasMatch boolBits widths pub rows)

private theorem reconstruct_fields {row : CrossingRow} {record : StraddleRecord}
    (h : reconstruct boolBits widths pub rows row = some record) :
    record.cycle = row.2.cycle ∧ record.kind = row.1.kind ∧ record.baseWord = row.2.baseWord := by
  unfold reconstruct at h
  split at h
  · cases h
    exact ⟨rfl, rfl, rfl⟩
  · contradiction

include straddling in
private theorem map_recordsAt {α : Type*} (cycle : ℕ) (f : CrossingRow → α)
    (g : StraddleRecord → α)
    (same : ∀ row ∈ rows, ∀ record, reconstruct boolBits widths pub rows row = some record →
      f row = g record) :
    (rows.filter fun row => row.2.cycle == cycle).map f =
      (StraddleRecord.recordsAt (records boolBits widths pub rows) cycle).map g := by
  unfold StraddleRecord.recordsAt records
  simp only [← List.filterMap_eq_map, List.filterMap_filter, List.filterMap_filterMap]
  apply List.filterMap_congr
  intro row hr
  obtain ⟨record, h⟩ : ∃ record, reconstruct boolBits widths pub rows row = some record := by
    rw [reconstruct, dite_eq_left (straddling row hr)]
    exact ⟨_, rfl⟩
  simp only [h, Option.bind_some, (reconstruct_fields boolBits widths pub rows h).1,
    Function.comp_apply, same row hr record h]

include deltas in
private theorem writeAt_eq_delta {row : CrossingRow} (hr : row ∈ rows)
    {record : StraddleRecord} (h : reconstruct boolBits widths pub rows row = some record)
    {K : ℕ} (k : Fin K) :
    (crossingPort row).writeAt k.val = record.delta k := by
  obtain ⟨_, kind, base⟩ := reconstruct_fields boolBits widths pub rows h
  simp only [crossingPort, Piop.Ports.Epoch1.CommittedRecord.writeAt,
    Piop.Ports.Epoch1.ofCrossing, List.foldl_cons, List.foldl_nil, Piop.Ports.PortAccess.writeAt,
    StraddleRecord.delta, StraddleRecord.applyIncrements, base]
  cases store : row.1.kind.isStore with
  | false => simp [Ext.Direction.writes, StraddleRecord.increment, kind, store]
  | true =>
    have delta := deltas row hr store record h
    have low : Piop.Ports.Epoch1.deltaLane row.2 0 = record.increment 0 := by
      rw [← BitVec.extractLsb'_append_eq_right (a := record.increment 1) (b := record.increment 0)]
      change _ = (Piop.Straddle.deltaPair record).extractLsb' 0 64
      rw [← delta]
      unfold Piop.Ports.Epoch1.deltaLane
      cases row.2.delta <;> rfl
    have high : Piop.Ports.Epoch1.deltaLane row.2 1 = record.increment 1 := by
      rw [← BitVec.extractLsb'_append_eq_left (a := record.increment 1) (b := record.increment 0)]
      change _ = (Piop.Straddle.deltaPair record).extractLsb' 64 64
      rw [← delta]
      unfold Piop.Ports.Epoch1.deltaLane
      cases row.2.delta <;> rfl
    by_cases first : k.val = row.2.baseWord
    · simp [first, Ext.Direction.writes, low]
    by_cases second : k.val = row.2.baseWord + 1
    · simp [second, Ext.Direction.writes, high]
    have outside : ¬ (row.2.baseWord ≤ k.val ∧ k.val < row.2.baseWord + 2) := by omega
    simp [first, second, outside]

include straddling deltas

/-- **The committed update table is the reconstructed one**.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::verify_stream` -/
theorem recordIncrement_eq_of_deltasMatch {R : Type*} [CommRing R]
    (k : Fin (2 ^ logKRam widths)) (i : Fin 64) (j : Fin T) :
    recordIncrement (R := R) widths rows k i j =
      Run.recordIncrement widths (records boolBits widths pub rows) k i j := by
  unfold recordIncrement Run.recordIncrement
  simp only [← Bool.beq_eq_decide_eq]
  apply congrArg List.sum
  apply map_recordsAt boolBits widths pub rows straddling
  intro row hr record h
  rw [writeAt_eq_delta boolBits widths pub rows deltas hr h]

/-- **The RAM history with committed updates is the reconstructed one**: `Epoch1.ramVal`,
`Epoch1.ramFinal` and `Epoch1.ramRead` are their epoch-5 versions on the reconstructed records,
for every committed table `bits`. -/
theorem history_eq_of_deltasMatch {R : Type*} [CommRing R] [CharP R 2]
    (bits : Fin T → Fin 256 → R) :
    ramVal widths bits rows pub = Run.ramVal widths bits (records boolBits widths pub rows) pub ∧
    ramFinal widths bits rows pub =
      Run.ramFinal widths bits (records boolBits widths pub rows) pub ∧
    ramRead widths bits rows pub =
      Run.ramRead widths bits (records boolBits widths pub rows) pub := by
  refine ⟨?_, ?_, ?_⟩ <;> funext <;>
    simp only [ramRead, Run.ramRead, ramVal, Run.ramVal, ramFinal, Run.ramFinal,
      recordIncrement_eq_of_deltasMatch boolBits widths pub rows straddling deltas]

/-- The epoch-1 base words of every Boolean table are the epoch-5 ones of the reconstructed
records. -/
theorem laneBase_eq_of_deltasMatch (boolBits' : Fin T → Fin 256 → Bool) :
    laneBase rows boolBits' widths pub =
      Run.laneBase (records boolBits widths pub rows) boolBits' widths pub := by
  funext j
  unfold laneBase Run.laneBase
  rw [(history_eq_of_deltasMatch boolBits widths pub rows straddling deltas
    (Protocol.boolTable boolBits')).2.2]

/-- The epoch-1 lane witness of every Boolean table is the epoch-5 one of the reconstructed
records. -/
theorem laneWitness_eq_of_deltasMatch (boolBits' : Fin T → Fin 256 → Bool) (cfg : Configuration)
    (lowestAddress : Word) :
    laneWitness rows boolBits' widths pub cfg lowestAddress =
      Run.laneWitness (records boolBits widths pub rows) boolBits' widths pub cfg
        lowestAddress := by
  funext j
  unfold laneWitness Run.laneWitness
  rw [laneBase_eq_of_deltasMatch boolBits widths pub rows straddling deltas]

/-- The epoch-1 table state of every Boolean table is the epoch-5 one of the reconstructed
records. -/
theorem tableState_eq_of_deltasMatch (boolBits' : Fin T → Fin 256 → Bool) :
    tableState rows boolBits' widths pub =
      Run.tableState (records boolBits widths pub rows) boolBits' widths pub := by
  funext j
  unfold tableState Run.tableState
  rw [(history_eq_of_deltasMatch boolBits widths pub rows straddling deltas
    (Protocol.boolTable boolBits')).1]

/-- The epoch-1 RAM access entry is the epoch-5 one of the reconstructed records. -/
theorem ramAccess_iff {R : Type*} [CommRing R] [CharP R 2] (bits : Fin T → Fin 256 → R) :
    RamAccess widths bits rows pub ↔
      Run.RamAccess widths bits (records boolBits widths pub rows) pub := by
  obtain ⟨val, _, read⟩ := history_eq_of_deltasMatch boolBits widths pub rows straddling deltas bits
  simp only [RamAccess, Run.RamAccess, val, read,
    recordIncrement_eq_of_deltasMatch boolBits widths pub rows straddling deltas]

/-- The epoch-1 output entry is the epoch-5 one of the reconstructed records. -/
theorem outputsAgree_iff {R : Type*} [CommRing R] [CharP R 2] (bits : Fin T → Fin 256 → R) :
    OutputsAgree widths bits rows pub ↔
      Run.OutputsAgree widths bits (records boolBits widths pub rows) pub := by
  unfold OutputsAgree Run.OutputsAgree
  rw [(history_eq_of_deltasMatch boolBits widths pub rows straddling deltas bits).2.1]

/-- The epoch-1 protection entry is the epoch-5 one of the reconstructed records. -/
theorem protectionHolds_iff {R : Type*} [CommRing R] [CharP R 2] (bits : Fin T → Fin 256 → R)
    (ws : List (ℕ × ℕ)) :
    ProtectionHolds widths bits rows pub ws ↔
      Run.ProtectionHolds widths bits (records boolBits widths pub rows) pub ws := by
  simp only [ProtectionHolds, Run.ProtectionHolds,
    recordIncrement_eq_of_deltasMatch boolBits widths pub rows straddling deltas]

/-- The epoch-1 lane-row entry is the epoch-5 one of the reconstructed records. -/
theorem laneRowsHold_iff {R : Type*} [CommRing R] [CharP R 2] (cfg : Configuration)
    (bits : Fin T → Fin 256 → R) (lowestAddress : Word) :
    LaneRowsHold cfg widths bits rows pub lowestAddress ↔
      Run.LaneRowsHold cfg widths bits (records boolBits widths pub rows) pub lowestAddress := by
  simp only [LaneRowsHold, Run.LaneRowsHold,
    laneWitness_eq_of_deltasMatch boolBits widths pub rows straddling deltas]

/-- The epoch-1 integer-record entry is the epoch-5 one of the reconstructed records. -/
theorem integerRecordsHold_iff {R : Type*} [CommRing R] [CharP R 2] (cfg : Configuration)
    (bits : Fin T → Fin 256 → R) :
    IntegerRecordsHold cfg widths bits rows pub ↔
      Run.IntegerRecordsHold cfg widths bits (records boolBits widths pub rows) pub := by
  simp only [IntegerRecordsHold, Run.IntegerRecordsHold,
    laneBase_eq_of_deltasMatch boolBits widths pub rows straddling deltas]

end Reconstructed

/-- **The record counts are the reconstructed ones**: when every row's class straddles, the rows
of each family naming a cycle are as many as the reconstructed records of that family naming it.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_counts` -/
theorem familyCount_eq {R : Type*} [CommRing R] [CharP R 2] {T : ℕ}
    (boolBits : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (rows : List CrossingRow)
    (straddling : RowsStraddle rows) (isStore : Bool) (j : Fin T) :
    familyCount (R := R) rows isStore j =
      Run.familyCount (records boolBits widths pub rows) isStore j := by
  have kinds := map_recordsAt boolBits widths pub rows straddling j.val
    (fun row => row.1.kind.isStore) (fun record => record.kind.isStore) (by
      intro row _ record h
      rw [(reconstruct_fields boolBits widths pub rows h).2.1])
  unfold familyCount Run.familyCount
  simpa only [List.filter_map, List.length_map, Function.comp_def, List.filter_filter,
    Bool.and_comm] using
    congrArg (fun xs => ((xs.filter fun b => b == isStore).length : R)) kinds

/-- **The epoch-1 routed witness identity is the epoch-5 one** of the reconstructed records. With
it, `Run.RoutesRealize` for the reconstructed records gives the epoch-1 identity.
`crates/binary-jolt-verifier/src/public/routes/source_list.rs::source_words_for` -/
theorem routedWitnessIdentity_iff {R : Type*} [CommRing R] [CharP R 2] {T : ℕ}
    (boolBits : Fin T → Fin 256 → Bool) (cfg : Configuration) (widths : ChunkWidths)
    (bits : Fin T → Fin 256 → R) (rows : List CrossingRow)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : Word)
    (routes : ConfiguredRoutes cfg) (straddling : RowsStraddle rows)
    (deltas : DeltasMatch boolBits widths pub rows) :
    RoutedWitnessIdentity cfg widths bits rows pub lowestAddress routes ↔
      Run.RoutedWitnessIdentity cfg widths bits (records boolBits widths pub rows) pub
        lowestAddress routes := by
  have counts := familyCount_eq (R := R) boolBits widths pub rows straddling
  have read := (history_eq_of_deltasMatch boolBits widths pub rows straddling deltas bits).2.2
  have sources : source widths bits rows pub cfg.zicclsm routes.straddleLoad =
      Run.source widths bits (records boolBits widths pub rows) pub cfg.zicclsm
        routes.straddleLoad := by
    funext r s j
    cases r <;> simp only [source, Run.source, counts, read]
  simp only [RoutedWitnessIdentity, Run.RoutedWitnessIdentity, routedWitness, Run.routedWitness,
    sources, crossingCorrection, Run.crossingCorrection, counts,
    laneWitness_eq_of_deltasMatch boolBits widths pub rows straddling deltas]

/-- **The crossing entry gives the epoch-5 entry of the reconstructed records**: the Boolean table
of `Epoch1.StraddleRecordsHold` embeds in `bits`, its committed increments are the reconstructed
ones, and the reconstructed records satisfy `Run.StraddleRecordsHold`.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::members` -/
theorem straddleRecordsHold_records {R : Type*} [CommRing R] [CharP R 2] {T : ℕ}
    (cfg : Configuration) (widths : ChunkWidths) (bits : Fin T → Fin 256 → R)
    (rows : List CrossingRow) (pub : PublicRows (logKRam widths) (logKBytecode widths))
    (holds : StraddleRecordsHold cfg widths bits rows pub) :
    ∃ boolBits : Fin T → Fin 256 → Bool,
      (∀ j c, bits j c = Protocol.Tables.ofBool (boolBits j c)) ∧
      DeltasMatch boolBits widths pub rows ∧
      Run.StraddleRecordsHold cfg widths bits (records boolBits widths pub rows) pub := by
  obtain ⟨straddling, bound, boolBits, embed, deltas, obligations⟩ := holds
  refine ⟨boolBits, embed, deltas, ?_, boolBits, embed, ?_⟩
  · intro record hr
    obtain ⟨row, mem, h⟩ := List.mem_filterMap.mp hr
    rw [(reconstruct_fields boolBits widths pub rows h).1]
    exact bound row mem
  · rw [← tableState_eq_of_deltasMatch boolBits widths pub rows straddling deltas,
      ← laneBase_eq_of_deltasMatch boolBits widths pub rows straddling deltas]
    exact obligations

end BinaryJoltQed.Constraints.Run.Epoch1
