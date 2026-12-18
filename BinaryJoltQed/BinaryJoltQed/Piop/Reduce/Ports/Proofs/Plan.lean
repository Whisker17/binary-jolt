import BinaryJoltQed.Piop.Reduce.Ports.Statements

/-!
# Coverage of the shared endpoint plan

Head reads sharing a carry transition use a single representative. Every read without a
representative has an empty RAM pointer and contributes only its public constant.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open Verifier.Transcript

variable {g : PortGeometry} {f : StraddleFamily}

/-- A read used by a family member has the corresponding indices and certificates. -/
def Used {g : PortGeometry} {f : StraddleFamily} : PortRead g f → Prop
  | .delta _ | .cycleValue _ => f = .store
  | .value j => f.hasValue j
  | .cycleMirror i => (g.shape f).cycleMirrored i = true
  | .baseDirect i | .baseMirror i => (g.shape f).baseMirrored i = true
  | .head t k => t < pointerChunks g.logRamWords ∧ k < pointerChunks g.logRamWords
  | .carry t k => t < 1 ∧ k < pointerChunks g.logRamWords
  | .source => False
  | _ => True

/-- Removing duplicate fields keeps the representative of every listed read. -/
private lemma field_mem {reads : List (PortRead g f)} {read : PortRead g f}
    (listed : read ∈ reads) : read.field ∈ (reads.map PortRead.field).eraseDups :=
  List.mem_eraseDups.mpr (List.mem_map_of_mem listed)

/-- The plan keeps the representative of every read listed in a digit block. -/
private lemma base_entry {r : PortRead g f} (chunk : Fin (g.shape f).baseChunks)
    (hr : r ∈ baseFields g f chunk) : r.field ∈ endpointPlan g f := by
  unfold endpointPlan
  apply field_mem
  have h : r ∈ (List.finRange (g.shape f).baseChunks).flatMap (baseFields g f) :=
    List.mem_flatMap.mpr ⟨chunk, List.mem_finRange _, hr⟩
  simp only [List.mem_append, h, or_true, true_or]

/-- The three possible carry transitions all occur in the corresponding digit block. -/
private lemma head_entry (t k : ℕ) (ht : t < pointerChunks g.logRamWords)
    (hk : k < pointerChunks g.logRamWords) :
    (PortRead.head (geometry := g) (family := f) t k).field ∈ endpointPlan g f := by
  let i : Fin (g.shape f).baseChunks := ⟨k, hk⟩
  by_cases hlt : t < k
  · have he : (PortRead.head t k : PortRead g f).field = (PortRead.head 0 k).field := by
      simp [PortRead.field, hlt]
    rw [he]
    exact base_entry i (by simp [baseFields, i])
  by_cases hEq : t = k
  · subst t
    apply base_entry i
    by_cases h : k = 0 <;> simp [baseFields, i, h]
  have he : (PortRead.head t k : PortRead g f).field = (PortRead.head (k + 1) k).field := by
    simp [PortRead.field, hlt, min_eq_right (show k + 1 ≤ t by omega)]
  rw [he]
  have hj : k + 1 < (g.shape f).baseChunks := by
    change k + 1 < pointerChunks g.logRamWords
    omega
  exact base_entry i (by simp [baseFields, i, hj])

/-- In a zero-width RAM pointer every base bit vector equals the all-zero vector. -/
private lemma empty_base (h : ¬ 0 < (g.shape f).baseChunks)
    (row : RecordRow f (g.shape f)) : row.baseAux = fun _ => false := by
  have hw : g.logRamWords = 0 := by
    change ¬ 0 < (g.logRamWords + 3) / 4 at h
    omega
  have hz : (g.shape f).baseAuxWidth = 0 := by
    change pointerWidth g.logRamWords = 0
    rw [hw]
    rfl
  funext i
  exact False.elim (by have := i.isLt; omega)

/-- Each used read has an endpoint field, or its linear part vanishes identically. -/
theorem plan_or_constant (r : PortRead g f) (hr : Used r) :
    r.field ∈ endpointPlan g f ∨
      ∀ (u : PortInput g) (p : FamilyParameters g f) (row : RecordRow f (g.shape f)) (l : F128),
        r.atPoint u p l row = r.constant u p l := by
  cases r with
  | head t k => exact .inl (head_entry t k hr.1 hr.2)
  | carry t k =>
    obtain ⟨ht, hk⟩ := hr
    have hzero : t = 0 := by omega
    subst t
    exact .inl (base_entry ⟨k, hk⟩ (by simp [baseFields]))
  | base =>
    by_cases h : 0 < (g.shape f).baseChunks
    · exact .inl (base_entry ⟨0, h⟩ (by simp [baseFields]))
    · right
      intro u p row l
      simp only [PortRead.constant, PortRead.atPoint, PortRead.atLane, empty_base h row]
  | basePadding =>
    by_cases h : 0 < (g.shape f).baseChunks
    · left
      unfold endpointPlan
      apply field_mem
      have hn : (List.finRange (g.shape f).baseChunks).isEmpty = false := by
        simp [h.ne']
      exact List.mem_append_right _ (by simp [hn])
    · right
      intro u p row l
      simp only [PortRead.constant, PortRead.atPoint, PortRead.atLane, empty_base h row]
  | baseDirect i | baseMirror i =>
    exact .inl (base_entry i (by simp [baseFields, show (g.shape f).baseMirrored i = true from hr]))
  | source => exact False.elim hr
  | _ =>
    left
    unfold endpointPlan
    apply field_mem
    simp only [Used] at hr
    simp [hr, -List.mem_flatMap]

end BinaryJoltQed.Piop.Reduce.Ports
