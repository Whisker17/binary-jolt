import BinaryJoltQed.Piop.Ports.Proofs.Run.Reconstruct

/-!
# RAM agreement for the epoch-1 extractor

The extractor and the scan both XOR the committed port writes into RAM. Only the native
write needs comparison, so agreement holds for every list of crossing rows, even before
checking the reconstructed records.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Piop.Ports.Epoch1 (cycleWrite history_zero history_succ)
open BinaryJoltQed.Protocol.Layout (ChunkWidths constraintChunks)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode OneHot)
open BinaryJoltQed.Rv64i (Program Word)

section Prefixes

variable {T : ℕ} (B : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (pub : PublicRows (logKRam widths) (logKBytecode widths)) (rows : List CrossingRow)
  (cfg : Configuration) {low : Word} {prog : Program}
  (encoded : Protocol.Configured.RowsEncoded cfg low pub)
  (listed : ListsProgram cfg prog low pub) (ramExp : logKRam widths ≤ 64)
  (hot : ∀ j, ∀ c ∈ constraintChunks widths, OneHot (B j) c.1 c.2)

include encoded listed ramExp hot

/-- The extracted RAM equals the committed-update scan at every prefix. Both stay fixed
after the last cycle. -/
theorem stateAt_ram_eq_scanRam :
    ∀ n, (stateAt B widths pub rows cfg n).ram = scanRam B widths rows pub n := by
  intro n
  funext k
  unfold scanRam scanWord
  induction n with
  | zero => simp [stateAt, Run.initialState, history_zero, Piop.Ports.Ram.ofFin, k.isLt]
  | succ n ih =>
    rw [stateAt, history_succ]
    by_cases hn : n < T
    · let j : Fin T := ⟨n, hn⟩
      have idx := Protocol.laneParts_ramIndex_toNat B widths j
        (fun c hc => hot j c (by simp [constraintChunks, hc])) ramExp
      have flag := storesAt_eq B widths pub encoded listed j (hot j)
      simp only [dite_eq_left hn, cycleState, stepWithRecords, scanWrite, ite_eq_left hn,
        cycleWrite, nativeWrite, recordDelta]
      rw [postTotal_ram _ _ _ _ (Protocol.laneParts_ramIndex_lt B widths j), ih,
        flag, idx, incWord_eq B widths, BitVec.xor_assoc]
    · simp [hn, scanWrite, ih]

/-- Before each cycle the extracted RAM is the RAM read from the committed tables. -/
theorem stateAt_ram_eq_tableState (j : Fin T) :
    (stateAt B widths pub rows cfg j.val).ram = (tableState rows B widths pub j).ram := by
  rw [stateAt_ram_eq_scanRam B widths pub rows cfg encoded listed ramExp hot]
  funext k
  exact ((scanAgreesWithHistory B widths pub rows hot).1 k j).symm

/-- After all cycles the extracted RAM is the final RAM of the scan. -/
theorem stateAt_ram_eq_scanFinal :
    (stateAt B widths pub rows cfg T).ram = scanFinal B widths rows pub :=
  stateAt_ram_eq_scanRam B widths pub rows cfg encoded listed ramExp hot T

end Prefixes

variable {logT : ℕ} (cfg : Configuration) (widths : ChunkWidths)
  (rows : List CrossingRow) (pub : PublicRows (logKRam widths) (logKBytecode widths))
  {low : Word} {prog : Program}
  (encoded : Protocol.Configured.RowsEncoded cfg low pub)
  (listed : ListsProgram cfg prog low pub) (ramExp : logKRam widths ≤ 64)

include encoded listed ramExp

/-- At every trace index, including the final one, extraction scans the Boolean reading
of the committed table. -/
theorem extract_ram_eq_scanRam {F : Type*} [DecidableEq F] [One F]
    (bits : Fin (2 ^ logT) → Fin 256 → F)
    (hot : ∀ j, ∀ c ∈ constraintChunks widths, OneHot (Run.boolOf bits j) c.1 c.2)
    (j : Fin (2 ^ logT + 1)) :
    (extract cfg widths bits rows pub j).ram = scanRam (Run.boolOf bits) widths rows pub j.val :=
  stateAt_ram_eq_scanRam (Run.boolOf bits) widths pub rows cfg encoded listed ramExp hot j.val

/-- For an embedded Boolean table, the field chunk equations supply the one-hot premise. -/
theorem scanAgreesWithExtract {F : Type} [Field F] [CharP F 2] [DecidableEq F]
    (bits : Fin (2 ^ logT) → Fin 256 → F) (B : Fin (2 ^ logT) → Fin 256 → Bool)
    (embed : ∀ j c, bits j c = Protocol.Tables.ofBool (B j c))
    (chunks : Protocol.ChunksOneHot widths bits) (j : Fin (2 ^ logT + 1)) :
    (extract cfg widths bits rows pub j).ram = scanRam B widths rows pub j.val := by
  have readback : Run.boolOf bits = B := by
    rw [show bits = fun j c => (Protocol.Tables.ofBool (B j c) : F) from
      funext fun j => funext (embed j)]
    exact Run.Sound.boolOf_embed B
  unfold extract
  rw [readback]
  exact stateAt_ram_eq_scanRam B widths pub rows cfg encoded listed ramExp
    (hot_of_embed B widths embed chunks) j.val

end BinaryJoltQed.Constraints.Run.Epoch1
