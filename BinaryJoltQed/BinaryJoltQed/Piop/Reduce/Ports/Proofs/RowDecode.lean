import BinaryJoltQed.Piop.Reduce.Ports.Proofs.MirrorDigits
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.WordProofs
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.DigitReads

/-!
# Decoding a row of flags and pointers

The second set flag, if present, would contribute a single nonzero product against earlier
flags. Once there is at most one flag, inactive rows must have zero pointers, while live rows
supply two bounded pointers and a catalogue pair.
-/

namespace BinaryJoltQed.Piop.Reduce.Ports

open BinaryJoltQed.Bytecode BinaryJoltQed.Rv64i Verifier.Transcript

/-- A pointer passes each certified digit's mirror check and each digit's padding check. -/
def CheckedPointer {bits : ℕ} (a : Fin (pointerWidth bits) → Bool) (s : F128) : Prop :=
  (∀ (p : Fin bits → F128) (i : Fin (pointerChunks bits)), digitWidth bits i ≠ 1 →
    (directRead p i).apply a * (directRead (fun j => 1 + p j) i).apply a =
      Protocol.mirrorTarget (digitPoint p i)) ∧
    ∀ i : Fin (pointerChunks bits), (paddingRead i).apply a * (1 + s) = 0

/-- The flag, pointer and carry equations at a fixed slot. -/
def RowChecks {g : PortGeometry} {f : StraddleFamily} (row : RecordRow f (g.shape f)) : Prop :=
  (∀ later, row.flagValue later *
    (∑ earlier ∈ Finset.univ.filter (· < later), row.flagValue earlier) = 0) ∧
    CheckedPointer row.cycleAux row.selectorSum ∧ CheckedPointer row.baseAux row.selectorSum ∧
    row.selectorSum * (∏ i, ((pointerReads g f).carryFactor 0 i).apply row.baseAux) = 0

variable {g : PortGeometry} {f : StraddleFamily} {bits : ℕ}

/-- The second true flag would have exactly one earlier true flag. -/
private theorem single_flag {n : ℕ} (b : Fin n → Bool)
    (h : ∀ j, bitValue (b j) * (∑ i ∈ Finset.univ.filter (· < j), bitValue (b i)) = 0) :
    (∀ i, b i = false) ∨ ∃ i, ∀ j, b j = decide (j = i) := by
  let active := Finset.univ.filter fun i => b i = true
  have mem (i) : i ∈ active ↔ b i = true := by simp [active]
  by_cases hActive : active.Nonempty
  · let first := active.min' hActive
    have hFirst : first ∈ active := Finset.min'_mem _ _
    have hOnly (j : Fin n) (hJ : j ≠ first) : b j = false := by
      by_contra hSet
      have hJSet : j ∈ active := (mem j).mpr (by simpa using hSet)
      have hRest : (active.erase first).Nonempty :=
        ⟨j, Finset.mem_erase.mpr ⟨hJ, hJSet⟩⟩
      let second := (active.erase first).min' hRest
      have hSecond : second ∈ active.erase first := Finset.min'_mem _ _
      obtain ⟨hne, hs⟩ := Finset.mem_erase.mp hSecond
      have hlt : first < second := lt_of_le_of_ne (Finset.min'_le _ _ hs) hne.symm
      have hSum : ∑ i ∈ Finset.univ.filter (· < second), bitValue (b i) = 1 := by
        rw [Finset.sum_eq_single_of_mem first (by simp [hlt])]
        · simp [bitValue, (mem _).mp hFirst]
        · intro i hi hi'
          have hFalse : i ∉ active := fun hx => (Finset.mem_filter.mp hi).2.not_ge
            (Finset.min'_le _ _ (Finset.mem_erase.mpr ⟨hi', hx⟩))
          simp [bitValue, ← mem, hFalse]
      have he := h second
      rw [hSum, (mem _).mp hs] at he
      simp [bitValue] at he
    refine Or.inr ⟨first, fun j => ?_⟩
    by_cases he : j = first
    · simp [he, (mem _).mp hFirst]
    · simp [he, hOnly j he]
  · refine Or.inl fun i => ?_
    exact Bool.eq_false_iff.mpr fun hi => hActive ⟨i, (mem i).mpr hi⟩

/-- Inactive padding forces every stored indicator of a checked pointer to vanish. -/
private theorem pointer_zero {a : Fin (pointerWidth bits) → Bool} (h : CheckedPointer a 0) :
    ∀ j, a j = false := by
  obtain ⟨x, _, hx⟩ := (mirror_digits_iff a).mp h.1
  intro column
  obtain ⟨i, j, rfl⟩ := cell_cover column
  have hd := h.2 i
  rw [paddingRead, hx, digit_eval, add_zero, mul_one] at hd
  have hz : (digitVal x i).val = 0 := by split at hd <;> simp_all
  simp [hx, encoded_cell, hz]

/-- The all-zero indicator array represents the pointer zero. -/
private theorem inactive_pointer {a : Fin (pointerWidth bits) → Bool} (h : ∀ j, a j = false) :
    CheckedPointer a 0 := by
  have he : a = encodedPointer bits 0 := by
    funext k
    obtain ⟨i, j, rfl⟩ := cell_cover k
    simp [h, encoded_cell, digitVal]
  refine ⟨(mirror_digits_iff a).mpr ⟨0, Nat.two_pow_pos _, he⟩, fun i => ?_⟩
  rw [he, paddingRead, digit_eval]
  simp [digitVal]

/-- The selected catalogue entry always describes a crossing access. -/
private theorem pair_crossing (i : Fin f.flagCount) :
    straddles (f.pair i).kind.width (f.pair i).offset = true := by
  have h : f.pair i ∈ f.pairs := List.get_mem _ _
  unfold StraddleFamily.pairs at h
  obtain ⟨kind, _, hm⟩ := List.mem_flatMap.mp h
  obtain ⟨offset, hs, he⟩ := List.mem_map.mp hm
  rw [← he]
  exact (List.mem_filter.mp hs).2

/-- A single selected flag and two encoded pointers determine a decoded record. -/
private theorem decode_live (ho : Overflow) (row : RecordRow f (g.shape f))
    (h : RowChecks (g := g) row) (flag : Fin f.flagCount)
    (hOnly : ∀ j, row.flag j = decide (j = flag)) :
    ∃ r, Decodes (pointerReads g f) row r := by
  obtain ⟨cycle, hc, hec⟩ := (mirror_digits_iff row.cycleAux).mp h.2.1.1
  obtain ⟨base, hb, heb⟩ := (mirror_digits_iff row.baseAux).mp h.2.2.1.1
  have hs : row.selectorSum = 1 := by
    simp [RecordRow.selectorSum, RecordRow.flagValue, hOnly, bitValue]
  have hInside : base + 1 < 2^g.logRamWords := by
    apply (ho g f base hb).mp
    simpa only [hs, one_mul, heb] using h.2.2.2
  let r : StraddleRecord :=
    ⟨cycle, (f.pair flag).kind, (f.pair flag).offset, pair_crossing flag,
      base, row.oldWord 0, row.oldWord 1, row.source⟩
  refine ⟨r, List.get_mem f.pairs flag, ?_, hc, hInside, hec, heb, rfl, rfl, fun _ => rfl⟩
  intro j
  have hn : f.pairs.Nodup := by cases f <;> decide
  rw [hOnly]
  exact decide_eq_decide.mpr hn.get_inj_iff.symm

/-- Canonical pointer bits satisfy the live checks because padding is disabled. -/
private theorem live_pointer {a : Fin (pointerWidth bits) → Bool} {x : ℕ}
    (hx : x < 2^bits) (he : a = encodedPointer bits x) : CheckedPointer a 1 :=
  ⟨(mirror_digits_iff a).mpr ⟨x, hx, he⟩, fun i => by simp [CharTwo.add_self_eq_zero]⟩

/-- In either direction, row checks concern only the selected record of this slot. -/
private theorem row_iff (ho : Overflow) (row : RecordRow f (g.shape f)) :
    RowChecks (g := g) row ↔ ∃ decoded : Option StraddleRecord,
      match decoded with
      | none => (∀ flag, row.flag flag = false) ∧ (∀ k, row.cycleAux k = false) ∧
          ∀ k, row.baseAux k = false
      | some r => Decodes (pointerReads g f) row r := by
  constructor
  · intro h
    rcases single_flag row.flag h.1 with hNone | ⟨flag, hOnly⟩
    · have hs : row.selectorSum = 0 := by
        simp [RecordRow.selectorSum, RecordRow.flagValue, bitValue, hNone]
      exact ⟨none, hNone, pointer_zero (hs ▸ h.2.1), pointer_zero (hs ▸ h.2.2.1)⟩
    · obtain ⟨r, hr⟩ := decode_live ho row h flag hOnly
      exact ⟨some r, hr⟩
  · rintro ⟨decoded, hd⟩
    cases decoded with
    | none =>
      obtain ⟨hNone, hc, hb⟩ := hd
      have hs : row.selectorSum = 0 := by
        simp [RecordRow.selectorSum, RecordRow.flagValue, bitValue, hNone]
      rw [RowChecks, hs, zero_mul]
      exact ⟨fun i => by simp [RecordRow.flagValue, bitValue, hNone], inactive_pointer hc,
        inactive_pointer hb, rfl⟩
    | some r =>
      change Decodes (pointerReads g f) row r at hd
      obtain ⟨flag, _, hOnly⟩ := live_flag hd
      have hBase : r.baseWord < 2^g.logRamWords := by have := hd.baseBound; omega
      rw [RowChecks, selector_live hd, one_mul]
      refine ⟨?_, live_pointer hd.cycleBound hd.cycle, live_pointer hBase hd.base, ?_⟩
      · intro j
        by_cases he : j = flag
        · subst j
          simp [RecordRow.flagValue, bitValue, hOnly]
        · simp [RecordRow.flagValue, bitValue, hOnly, he]
      · rw [hd.base]
        exact (ho g f r.baseWord hBase).mpr hd.baseBound

/-- Slotwise choices combine to a table decoding, including the inactive slots. -/
theorem rows_iff (ho : Overflow) {g : PortGeometry} {f : StraddleFamily}
    (table : Vertex (g.recordBits f) → RecordRow f (g.shape f)) :
    (∀ s, RowChecks (g := g) (table s)) ↔ ∃ decoded, TableDecodes (pointerReads g f) table decoded := by
  constructor
  · intro h
    choose decoded hd using fun s => (row_iff ho (g := g) (table s)).mp (h s)
    exact ⟨decoded, hd⟩
  · rintro ⟨decoded, hd⟩ s
    exact (row_iff ho (g := g) (table s)).mpr ⟨decoded s, hd s⟩

end BinaryJoltQed.Piop.Reduce.Ports
