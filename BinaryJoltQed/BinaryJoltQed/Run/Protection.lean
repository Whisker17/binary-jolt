import BinaryJoltQed.Run.Sound.Words
import BinaryJoltQed.Run.Statements.RV64I

/-!
With one selected RAM word per cycle, the protection equation is equivalent to equality
of consecutive RAM histories at every protected word, including after the last cycle.
-/

namespace BinaryJoltQed.Run

open BinaryJoltQed.Protocol (ProtectedStoresKeep ProtectedWord)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables
open Sound (ramAt)

variable {F : Type} [Field F] [CharP F 2] {T : ℕ} {widths : ChunkWidths}
  {bits : Fin T → Fin 256 → F} {pub : PublicRows (logKRam widths) (logKBytecode widths)}

/-- The mask in a characteristic-two field is the image of the binary mask, even when
intervals overlap. -/
private theorem mask_map {n : ℕ} (ws : List (ℕ × ℕ)) (k : Fin (2 ^ n)) :
    protectedMask (R := F) ws k = bitHom (protectedMask (R := ZMod 2) ws k) := by
  induction ws with
  | nil => simp [protectedMask]
  | cons w ws ih =>
    unfold protectedMask at *
    simp only [List.map_cons, List.sum_cons, map_add, Protocol.Tables.map_indicator, ih]

/-- A one-hot RAM address isolates the selected word's increment in the protection sum. -/
theorem protectedStoresKeep_iff (ws : List (ℕ × ℕ))
    (hot : Protocol.RamAccess widths bits pub) :
    ProtectedStoresKeep widths bits pub ws ↔
      ∀ (j : Fin T) k, ProtectedWord ws k → ∀ i,
        ramAt widths bits pub k i (j.val + 1) = ramAt widths bits pub k i j.val := by
  constructor
  · intro keep j k hk i
    obtain ⟨r, hr, -⟩ := hot j
    rw [Sound.ramAt_succ _ _ _ _ _ _ j.isLt, hr]
    by_cases he : k = r
    · subst r
      have h := keep i j
      have hm : protectedMask (R := F) ws k = 1 := by
        rw [mask_map, show protectedMask (R := ZMod 2) ws k = 1 from hk, map_one]
      simp [hr, hm] at h
      simp [h]
    · simp [he]
  · intro keep i j
    obtain ⟨r, hr, -⟩ := hot j
    have hm := mask_map (F := F) ws r
    by_cases hk : ProtectedWord ws r
    · have h := keep j r hk i
      rw [Sound.ramAt_succ _ _ _ _ _ _ j.isLt] at h
      simp [hr] at h
      rw [show protectedMask (R := ZMod 2) ws r = 1 from hk, map_one] at hm
      simpa [hr, hm] using h
    · have hz : protectedMask (R := ZMod 2) ws r = 0 := by
        unfold ProtectedWord at hk
        revert hk
        generalize protectedMask (R := ZMod 2) ws r = x
        fin_cases x
        · exact fun _ => rfl
        · exact fun h => False.elim (h rfl)
      rw [hz, map_zero] at hm
      simp [hr, hm]

end BinaryJoltQed.Run
