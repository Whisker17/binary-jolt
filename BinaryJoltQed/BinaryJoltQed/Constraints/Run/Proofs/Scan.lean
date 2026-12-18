import BinaryJoltQed.Constraints.Run.Proofs.Basic

/-!
# Prefixes of the RAM scan

The RAM scan accumulates the native store increments and the contributions of straddle
records over each prefix.
-/

namespace BinaryJoltQed.Constraints.Run

open BinaryJoltQed.Rv64i hiding ofBool
open BinaryJoltQed.Rv64i.StraddleRecord (recordsAt)
open BinaryJoltQed.Bytecode (Configuration BytecodeRow BaseWords SourceParts Variant stores)
open BinaryJoltQed.Protocol (boolTable wordOf laneParts)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

open Protocol.Layout
open Protocol.Tables (ofBool bitHom mapTable)
open BinaryJoltQed.Run.Sound (ramAt ramAt_zero ramAt_succ sum_prefix_succ post_ram)

variable {T : ℕ} (B : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (records : List StraddleRecord) (pub : PublicRows (logKRam widths) (logKBytecode widths))

/-- Both word encodings read the same 64 low columns in little-endian order. -/
theorem incWord_eq (j : Fin T) : incWord B j = (laneParts B widths j).inc := by
  apply Run.Sound.word_ext
  intro i
  simp only [incWord, laneParts, Protocol.getLsbD_boolWord, BitVec.getLsbD_ofFnLE,
    i.isLt, ↓reduceDIte, readColumn]
  rw [dite_eq_left (show incColumn i < width by unfold incColumn width; omega)]
  rfl

/-- The configured store digit depends only on the name of the variant. -/
theorem store_digit (cfg : Configuration) (row : BytecodeRow) :
    row.variant.any (Protocol.Configured.isStore cfg) = stores row := by
  unfold stores Protocol.Configured.isStore
  cases row.variant with
  | none => rfl
  | some v =>
    simp only [Option.any_some, Variant.lineFor_eq_withFlags cfg]
    cases cfg.zicclsm <;> cases cfg.ap <;> cases v <;> rfl

/-- The bit history through any prefix is the corresponding bit of the scanned RAM. -/
theorem scan_prefix_bits (increment : RecordIncrementEq)
    (hot : ∀ j, ∀ c ∈ constraintChunks widths, Protocol.Tables.OneHot (B j) c.1 c.2)
    (k : Fin (2 ^ logKRam widths)) (i : Fin 64) (n : ℕ) (hn : n ≤ T) :
    ramAt widths (boolTable B) pub k i n +
      (∑ l : Fin T, (if l.val < n then 1 else 0) * recordIncrement widths records k i l) =
        Protocol.Tables.wordBit (scanRam B widths records pub n k) i := by
  induction n with
  | zero => simp [ramAt_zero, scanRam, Protocol.Tables.initialRam]
  | succ n ih =>
    have lt : n < T := hn
    let j : Fin T := ⟨n, lt⟩
    obtain ⟨hk, fetch⟩ := Protocol.bytecodeRowSelected_bytecodeIndex (R := ZMod 2) widths B j
      (fun c hc => hot j c (by simp [constraintChunks, hc]))
    have store : Protocol.Tables.store widths (boolTable B) pub j =
        ofBool (storesAt B widths pub j) := by
      unfold Protocol.Tables.store storesAt
      rw [dite_eq_left hk]
      exact fetch _
    have sel : Protocol.Tables.ramRa widths (boolTable B) k j =
        if k.val = ramIndex widths (B j) then 1 else 0 :=
      Protocol.Tables.ramRa_oneHot widths B j
        (fun c hc => hot j c (by simp [constraintChunks, hc])) k
    have inc : Protocol.Tables.incTable (boolTable B) i j =
        ofBool ((incWord B j).getLsbD i) := by
      rw [incWord_eq B widths, laneParts, Protocol.getLsbD_boolWord]
      exact Protocol.Tables.column_ofBool B j _
    rw [ramAt_succ _ _ _ _ _ _ lt, sum_prefix_succ, dite_eq_left lt, add_add_add_comm,
      ih lt.le, store, sel, inc, increment]
    simp only [scanRam, dite_eq_left lt]
    simp only [Protocol.Tables.wordBit, BitVec.getLsbD_xor, Protocol.Tables.ofBool_xor, add_assoc]
    by_cases he : k.val = ramIndex widths (B j) <;> cases hs : storesAt B widths pub j <;>
      simp [Protocol.Tables.ofBool, show (⟨n, lt⟩ : Fin T) = j from rfl, he,
        show (ramIndex widths (B j) = k.val) ↔ k.val = ramIndex widths (B j) from eq_comm]

/-- The native RAM update of the extractor reads its old word from the current state. -/
theorem postTotal_ram {K : ℕ} (σ : State K) (row : BytecodeRow) (parts : SourceParts)
    (next : Word) (h : parts.ramIndex.toNat < K) (k : Fin K) :
    (Run.postTotal σ row (Run.stateBase σ row parts next) parts).ram k =
      σ.ram k ^^^ (if stores row = true ∧ parts.ramIndex.toNat = k.val then parts.inc else 0) := by
  rw [Run.postTotal, dite_eq_left h, post_ram]
  by_cases e : k = ⟨parts.ramIndex.toNat, h⟩
  · subst k
    cases hs : stores row <;> simp [Run.stateBase, h, hs]
  · have ne : parts.ramIndex.toNat ≠ k.val := fun he => e (Fin.ext he.symm)
    simp [e, ne]

/-- The mirror equations transfer along the injective embedding of the prime field. -/
theorem hot_of_embed {F : Type} [Field F] [CharP F 2] {bits : Fin T → Fin 256 → F}
    (embed : ∀ j c, bits j c = ofBool (B j c)) (chunks : Protocol.ChunksOneHot widths bits) :
    ∀ j, ∀ c ∈ constraintChunks widths, Protocol.Tables.OneHot (B j) c.1 c.2 := by
  have mapped : bits = mapTable bitHom (boolTable B) :=
    (funext fun j => funext fun c => embed j c).trans (Protocol.Tables.embed_eq_mapTable B)
  apply Run.Sound.oneHot_of_chunksOneHot
  intro c j
  obtain ⟨v, hv⟩ := chunks c j
  refine ⟨v, fun u => Run.Sound.bitHom_injective (F := F) ?_⟩
  rw [← Protocol.Tables.mirrorChunk_map, ← mapped, hv u, Protocol.Tables.map_indicator]

/-- The store bit of the fetched public row agrees with the scan even for invalid rows. -/
theorem storesAt_eq {cfg : Configuration} {low : Word} {prog : Program}
    (encoded : Protocol.Configured.RowsEncoded cfg low pub)
    (listed : ListsProgram cfg prog low pub) (j : Fin T)
    (hot : ∀ c ∈ constraintChunks widths, Protocol.Tables.OneHot (B j) c.1 c.2) :
    storesAt B widths pub j = stores (laneRow cfg B widths pub j) := by
  obtain ⟨hk, hf⟩ := Protocol.bytecodeRowSelected_bytecodeIndex (R := ZMod 2) widths B j
    (fun c hc => hot c (by simp [constraintChunks, hc]))
  let k := (⟨_, hk⟩ : Fin (2 ^ logKBytecode widths))
  have fetch : ∀ f, Protocol.Tables.fetch widths (boolTable B) f j = f k := hf
  unfold storesAt
  rw [dite_eq_left hk, ← store_digit cfg]
  cases valid : pub.valid k with
  | true =>
    obtain ⟨_, _, _, _, stored⟩ := listed _ valid
    rw [fetched_variant stored fetch]
    exact stored.store
  | false =>
    have zero : (fun q => Protocol.Tables.variant widths (boolTable B) pub q j) = fun _ => 0 := by
      funext q
      simp only [Protocol.Tables.variant, fetch, (encoded.invalid _ valid).1]
      rfl
    have none : Protocol.selected (fun _ : Fin (2 ^ 6) => (0 : ZMod 2)) = Option.none := by decide
    simp only [laneRow, zero, none]
    exact (encoded.invalid _ valid).2.2.2.2.2.1

end BinaryJoltQed.Constraints.Run
