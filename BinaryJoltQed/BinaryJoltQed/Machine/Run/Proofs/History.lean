import BinaryJoltQed.Constraints.Run.Proofs.Statements
import BinaryJoltQed.Run.Protection
import BinaryJoltQed.Run.Complete.Entries

/-!
# Reading the configured RAM scan and its two protection equations

At a selected RAM address the two protection equations force the native and record updates
to vanish separately.
-/

namespace BinaryJoltQed.Machine.Run

open BinaryJoltQed.Constraints.Run
open BinaryJoltQed.Rv64i hiding ofBool
open BinaryJoltQed.Bytecode (BytecodeRow BaseWords SourceParts Configuration)
open BinaryJoltQed.Protocol (boolTable ProtectedWord)
open BinaryJoltQed.Protocol.Layout (ChunkWidths constraintChunks ramIndex)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode ofBool wordBit bitHom)
open BinaryJoltQed.Run.Sound (word_ext)
open private mask_map from BinaryJoltQed.Run.Protection

/-- A record checks only the RAM of the pre-state and the live fields of the base words. -/
theorem move_records {K : ℕ} {cfg : Configuration} {σ τ : State K} {bc : BytecodeRow}
    {base next : BaseWords} {parts : SourceParts} {records : List StraddleRecord} {j : ℕ}
    (h : StraddleObligations cfg σ bc base parts records j)
    (mem : σ.ram = τ.ram) (rd : base.rdPreValue = next.rdPreValue) :
    StraddleObligations cfg τ bc next parts records j := by
  refine ⟨h.parity, fun r hr => ?_⟩
  have a := h.agrees r hr
  exact ⟨a.kind, a.baseWord, a.offset, a.inside, by rw [← mem]; exact a.oldLow,
    by rw [← mem]; exact a.oldHigh, by rw [← rd]; exact a.source, by rw [← rd]; exact a.result⟩

variable {T : ℕ} {widths : ChunkWidths} {B : Fin T → Fin 256 → Bool}
  {pub : PublicRows (logKRam widths) (logKBytecode widths)} {records : List StraddleRecord}
  {F : Type} [Field F] [CharP F 2]

/-- Each chunk in the committed row selects a unique digit, possibly the implicit zero. -/
def Hot (widths : ChunkWidths) (B : Fin T → Fin 256 → Bool) : Prop :=
  ∀ j, ∀ c ∈ constraintChunks widths, Protocol.Tables.OneHot (B j) c.1 c.2

/-- The final history in the proof field reads the bits of the scanned word. -/
theorem scan_final_bits (hot : Hot widths B) (k : Fin (2 ^ logKRam widths)) (i : Fin 64) :
    ramFinal widths (fun j c => (ofBool (B j c) : F)) records pub k i =
      wordBit (scanRam B widths records pub T k) i := by
  have h := scan_prefix_bits B widths records pub recordIncrement_eq hot k i T le_rfl
  rw [Run.Sound.sum_prefix_of_le _ le_rfl, ← Run.Sound.ramFinal_eq_ramAt] at h
  rw [ramFinal, Protocol.Tables.embed_eq_mapTable, Protocol.Tables.ramFinal_map, ←
    Protocol.Tables.map_wordBit (bitHom : ZMod 2 →+* F), ← h]
  simp only [map_add, map_sum, recordIncrement_eq F, recordIncrement_eq (ZMod 2), Protocol.Tables.map_ofBool]

/-- The native part of the scan changes at most the one selected RAM word. -/
def nativeDelta (widths : ChunkWidths) (B : Fin T → Fin 256 → Bool)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (j : Fin T)
    (k : Fin (2 ^ logKRam widths)) : Word :=
  if storesAt B widths pub j = true ∧ ramIndex widths (B j) = k.val then incWord B j else 0

/-- The scan combines the native and record updates by XOR. -/
theorem scan_step (j : Fin T) (k : Fin (2 ^ logKRam widths)) :
    scanRam B widths records pub (j.val + 1) k =
      scanRam B widths records pub j.val k ^^^ nativeDelta widths B pub j k ^^^
        recordDelta records j.val k := by
  simp only [scanRam, dite_eq_left j.isLt, nativeDelta]

/-- The mask is a bit even for overlapping intervals. -/
private theorem mask_value (ws : List (ℕ × ℕ)) (k : Fin (2 ^ logKRam widths))
    [Decidable (ProtectedWord ws k)] :
    Protocol.Tables.protectedMask (R := F) ws k = if ProtectedWord ws k then 1 else 0 := by
  rw [mask_map]
  split
  · rename_i h
    rw [show Protocol.Tables.protectedMask (R := ZMod 2) ws k = 1 from h, map_one]
  · rename_i h
    unfold ProtectedWord at h
    generalize Protocol.Tables.protectedMask (R := ZMod 2) ws k = x at *
    fin_cases x
    · exact map_zero _
    · exact (h rfl).elim

/-- Vanishing embedded bits are equivalent to a zero word. -/
private theorem zero_word (F : Type) [Field F] (x : Word) :
    (∀ i : Fin 64, (wordBit x i : F) = 0) ↔ x = 0 := by
  constructor
  · intro bits
    apply word_ext
    intro i
    simpa [wordBit, ofBool] using bits i
  · rintro rfl i
    simp [wordBit, ofBool]

/-- With a selected address, each protection equation sets its own update to zero. -/
theorem protection_iff (F : Type) [Field F] [CharP F 2] (hot : Hot widths B)
    (ws : List (ℕ × ℕ)) :
    ProtectionHolds widths (fun j c => (ofBool (B j c) : F)) records pub ws ↔
      ∀ (j : Fin T) k, ProtectedWord ws k →
        nativeDelta widths B pub j k = 0 ∧ recordDelta records j.val k = 0 := by
  classical
  have native (j : Fin T) (i : Fin 64) :
      let bits := fun j c => (ofBool (B j c) : F)
      (∑ k, Protocol.Tables.ramRa widths bits k j * Protocol.Tables.protectedMask ws k) *
        Protocol.Tables.store widths bits pub j * Protocol.Tables.incTable bits i j = 0 ↔
      ∀ k, ProtectedWord ws k → (wordBit (nativeDelta widths B pub j k) i : F) = 0 := by
    intro bits
    obtain ⟨hr, sel⟩ := Protocol.ramWordSelected_ramIndex (R := F) widths B j
      (fun c hc => hot j c (by simp [constraintChunks, hc]))
    obtain ⟨hb, fetch⟩ := Protocol.bytecodeRowSelected_bytecodeIndex (R := F) widths B j
      (fun c hc => hot j c (by simp [constraintChunks, hc]))
    let r : Fin (2 ^ logKRam widths) := ⟨_, hr⟩
    have store : Protocol.Tables.store widths bits pub j = ofBool (storesAt B widths pub j) := by
      unfold Protocol.Tables.store storesAt
      rw [dite_eq_left hb]
      exact fetch _
    have inc : Protocol.Tables.incTable bits i j = wordBit (incWord B j) i := by
      rw [incWord_eq B widths]
      simp only [wordBit, Protocol.laneParts, Protocol.getLsbD_boolWord]
      exact Protocol.Tables.column_ofBool B j _
    rw [store, inc]
    change (∀ k, Protocol.Tables.ramRa widths bits k j = if k = r then 1 else 0) at sel
    simp only [sel, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte,
      mask_value]
    have idx (k : Fin (2 ^ logKRam widths)) : ramIndex widths (B j) = k.val ↔ r = k :=
      by change r.val = k.val ↔ _; exact Fin.ext_iff.symm
    constructor
    · intro h k hk
      by_cases e : r = k
      · subst k
        cases hs : storesAt B widths pub j <;>
          simp [nativeDelta, idx, hs, hk, ofBool, wordBit] at h ⊢
        exact h
      · simp [nativeDelta, idx, e, wordBit, ofBool]
    · intro h
      by_cases hk : ProtectedWord ws r
      · have eq := h r hk
        cases hs : storesAt B widths pub j <;>
          simp [nativeDelta, idx, hs, hk, ofBool, wordBit] at eq ⊢
        exact eq
      · simp [hk]
  constructor
  · rintro ⟨hn, hr⟩ j k hk
    refine ⟨(zero_word F _).mp fun i => (native j i).mp (hn i j) k hk,
      (zero_word F _).mp fun i => ?_⟩
    simpa only [mask_value, ite_eq_left hk, one_mul, recordIncrement_eq F, wordBit] using hr k i j
  · intro h
    refine ⟨fun i j => (native j i).mpr fun k hk => (zero_word F _).mpr (h j k hk).1 i,
      fun k i j => ?_⟩
    by_cases hk : ProtectedWord ws k
    · simp [recordIncrement_eq F, (h j k hk).2, ofBool]
    · simp [mask_value, hk]

end BinaryJoltQed.Machine.Run
